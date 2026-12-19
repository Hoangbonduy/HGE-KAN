"""Audit shared residual Ridge against a saved frozen-backbone reference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from layers_KAEM import channel_residual as ridge
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint
    cfg = json.loads((checkpoint/'config.json').read_text())
    reference = json.loads((checkpoint/'residual_ridge/report.json').read_text())
    source_hashes = {str(p): digest(p) for p in
                     [checkpoint/'checkpoint.pth', checkpoint/'config.json', ROOT/'dataset/ETTh2.csv']}
    for name, value in reference['hashes'].items():
        if name.endswith('checkpoint.pth'):
            assert digest(checkpoint/'checkpoint.pth') == value, 'Different reference backbone'
        if name.endswith('ETTh2.csv'):
            assert digest(ROOT/'dataset/ETTh2.csv') == value, 'Different dataset'
    torch.set_num_threads(4)
    import torch_directml
    device = torch_directml.device(0)
    ts = cfg['two_stream_config']
    model = Model(active_bands=len(cfg['active_bands']), basis_type=cfg['basis_type'],
                  legendre_degree=cfg['basis_count'], conditioner_type='two_stream',
                  hidden=cfg['hidden'], dropout=cfg['dropout'], cmax=cfg['cmax'],
                  order=cfg['order'], radius=cfg['radius'], intervals=cfg['intervals'],
                  revin_affine=cfg['revin_affine'], **ts).float()
    model.load_state_dict(torch.load(checkpoint/'checkpoint.pth', map_location='cpu', weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.to(device)
    frame = pd.read_csv(ROOT/'dataset/ETTh2.csv')
    channels = list(frame.columns[1:])
    assert channels == cfg['channels'] == [s['channel'] for s in reference['selected']]
    scaler = StandardScaler().fit(frame.iloc[:8640, 1:].values)
    values = scaler.transform(frame.iloc[:, 1:].values).astype(np.float32)
    with np.load(checkpoint/'residual_ridge/ridge_weights.npz') as saved:
        assert list(saved['channels']) == channels
        assert np.allclose(saved['scaler_mean'], scaler.mean_, atol=1e-12, rtol=0)
        assert np.allclose(saved['scaler_scale'], scaler.scale_, atol=1e-12, rtol=0)
        saved_weights = saved['weights'].copy()
    data = {}
    for split, (start, end) in {'train': (0, 8640), 'val': (8544, 11520), 'test': (11424, 14400)}.items():
        feats, residuals, bases = [], [], []
        for i in range(start, end-191, 64):
            indices = range(i, min(i+64, end-191))
            batch = torch.from_numpy(np.stack([values[j:j+192] for j in indices]))
            x = batch[:, :96]
            y = batch[:, 96:].numpy()
            base = model(x.to(device)).cpu().numpy().transpose(0, 2, 1)
            centered = (x.transpose(1, 2)-x.transpose(1, 2).mean(-1, keepdim=True)).numpy().astype(np.float64)
            shared = ridge.features(x.transpose(1, 2))
            assert np.array_equal(centered, shared)
            # Shared Torch centering retains the original float32 reduction order.
            feats.append(shared)
            residuals.append(y.transpose(0, 2, 1).astype(np.float64)-base.astype(np.float64))
            bases.append(base)
        data[split] = tuple(np.concatenate(a) for a in (feats, residuals, bases))
        assert len(data[split][0]) == reference['window_counts'][split]
        print('Extracted audit split:', split, flush=True)
    xt, rt, _ = data['train']; xv, rv, _ = data['val']
    weights, selected = ridge.fit(xt, rt, xv, rv, reference['alpha_grid'])
    print('Selected:',selected,'Reference:',[s['alpha'] for s in reference['selected']],flush=True)
    alpha_match = selected == [s['alpha'] for s in reference['selected']]
    checks = {}
    for split, (x, residual, base) in data.items():
        assert np.array_equal(ridge.apply(base, x, np.zeros_like(weights)), base)
        corrected = residual-np.einsum('nci,cij->ncj', x, weights)
        independent = residual-np.stack([x[:,c]@saved_weights[c] for c in range(7)], axis=1)
        mse = float(np.square(corrected).mean())
        gap = abs(mse-reference['metrics'][split]['mse'])
        print(split, 'mse',mse,'gap',gap,flush=True)
        assert gap <= 1e-6, (split, gap)
        assert abs(mse-float(np.square(independent).mean())) <= 1e-6
        checks[split] = dict(mse=mse, reference_mse=reference['metrics'][split]['mse'], absolute_mse_difference=gap)
    out=ROOT/'results/residual_ridge_step0'
    out.mkdir(parents=True, exist_ok=True)
    ridge.save(out/'ridge_roundtrip.npz', weights, channels)
    assert np.array_equal(ridge.load(out/'ridge_roundtrip.npz', channels), weights)
    try:
        ridge.load(out/'ridge_roundtrip.npz', channels[::-1])
    except ValueError:
        pass
    else:
        raise AssertionError('Channel permutation was accepted')
    # Centered constants produce zero correction: there is no fitted intercept.
    assert not ridge.features(np.ones((2,7,96),np.float32)).any()
    model.cpu()
    assert all(torch.equal(v, before[k]) for k,v in model.state_dict().items())
    assert all(digest(Path(p)) == v for p,v in source_hashes.items())
    result=dict(passed=True, metrics=checks, selected_alpha=selected, channels=channels,
        alpha_selection_exact=alpha_match, reference_selected_alpha=[s["alpha"] for s in reference["selected"]],
        pass_criterion="MSE difference <= 1e-6 and pipeline invariants; see alpha_selection_exact",
        zero_weights_preserve_backbone=True, save_load_exact=True, fit_intercept=False,
        backbone_unchanged=True, double_scale_applied=False, source_hashes=source_hashes,
        reference_source_missing=True,
        reference_note='Original runner is absent; checked its recorded eigensolver protocol and saved alpha/weights/metrics.')
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
