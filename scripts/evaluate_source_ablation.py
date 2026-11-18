"""Audit one frozen checkpoint: saved sources, validation-reselected sources, and own history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.HGE_KAN_2 import Model
from data_provider.data_factory import data_provider
from utils.metrics import MSE, MAE


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_state(model):
    slots = model.selected_slots
    valid = bool(((slots >= 0) & (slots < model.enc_in-1)).all())
    active = model.source_stage == 4 and valid
    result = dict(source_stage=model.source_stage, selected_slots=slots.tolist(),
                  all_sources_assigned=valid, mixing_active=active)
    if valid:
        ids = model.mixer.source_indices.gather(1, slots[:,None]).squeeze(1)
        weights = model.mixer.alpha.tanh().gather(1, slots[:,None]).squeeze(1)
        result.update(source_indices=ids.tolist(), selected_tanh_weights=weights.detach().tolist(),
                      nonzero_selected_weights=int(torch.count_nonzero(weights)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/v1/checkpoint.pth')
    parser.add_argument('--output', type=Path, default=ROOT/'logs/v1_source_ablation.json')
    options = parser.parse_args()
    checkpoint = options.checkpoint.resolve()
    original_hash = file_hash(checkpoint)
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    metadata_keys = []
    if isinstance(payload, dict) and 'state_dict' in payload:
        metadata_keys = [str(key) for key in payload if key != 'state_dict']
        state = payload['state_dict']
    elif isinstance(payload, dict) and 'model_state_dict' in payload:
        metadata_keys = [str(key) for key in payload if key != 'model_state_dict']
        state = payload['model_state_dict']
    else:
        state = payload
    if all(key.startswith('module.') for key in state):
        state = {key[len('module.'):]:value for key,value in state.items()}
    horizon, length = state['forecast_head.weight'].shape
    channels = state['normalize_layer.affine_weight'].numel()
    cfg = SimpleNamespace(
        enc_in=channels, seq_len=length, pred_len=horizon, label_len=0,
        source_stage=4, data='ETTh1', root_path=str(ROOT/'dataset'), data_path='ETTh1.csv',
        features='M', target='OT', embed='timeF', freq='h', seasonal_patterns='Monthly',
        task_name='long_term_forecast', batch_size=32, num_workers=0, augmentation_ratio=0)
    if not (ROOT/'dataset/ETTh1.csv').is_file():
        raise FileNotFoundError(ROOT/'dataset/ETTh1.csv')
    model = Model(cfg).cpu().eval()
    model.load_state_dict(state, strict=True)
    parameters = {name:p.detach().clone() for name,p in model.named_parameters()}
    saved_slots = model.selected_slots.clone()
    saved_gate = gate_state(model)
    print('Checkpoint saved-source state:', json.dumps(saved_gate), flush=True)
    _, validation_loader = data_provider(cfg, 'val')
    test_data, test_loader = data_provider(cfg, 'test')
    total, windows = None, 0
    with torch.no_grad():
        for x, _, _, _ in validation_loader:
            scores = model.score_sources(x.float())
            assert torch.isfinite(scores).all()
            sums = scores.sum(0)
            total = sums if total is None else total + sums
            windows += x.shape[0]
        model.select_sources(total / windows)
    selected_slots = model.selected_slots.clone()
    calibrated_gate = gate_state(model)
    assert calibrated_gate['mixing_active']
    print('After validation-only source selection:', json.dumps(calibrated_gate), flush=True)
    outputs = {mode:[] for mode in ('saved_sources','validation_sources','source_off')}
    truth = []
    with torch.no_grad():
        for step, (x, y, xm, ym) in enumerate(test_loader):
            x, y, xm, ym = [item.float() for item in (x,y,xm,ym)]
            target = y[:,-horizon:,:]
            for mode in outputs:
                model.source_stage = 0 if mode == 'source_off' else 4
                model.selected_slots.copy_(saved_slots if mode == 'saved_sources' else selected_slots)
                forecast = model(x, xm, None, ym)
                assert forecast.shape == target.shape
                assert torch.isfinite(forecast).all()
                # Independently verify which arithmetic branch actually ran.
                if step == 0:
                    history = model.normalized_history(x)
                    if mode != 'source_off' and gate_state(model)['mixing_active']:
                        slots = model.selected_slots.view(1,channels,1).expand(x.shape[0],-1,-1)
                        pairs, _, _, _ = model.pair_forecasts(history, slots)
                        expected = pairs.squeeze(2).transpose(1,2)
                    else:
                        expected = model.normalize_layer(model.forecast_head(history).transpose(1,2), 'denorm')
                    torch.testing.assert_close(forecast, expected)
                outputs[mode].append(forecast.numpy())
            truth.append(target.numpy())
    truth = np.concatenate(truth, axis=0)
    arrays = {mode:np.concatenate(parts, axis=0) for mode,parts in outputs.items()}
    metrics = {mode:dict(mse=float(MSE(prediction, truth)), mae=float(MAE(prediction, truth)))
               for mode,prediction in arrays.items()}
    unchanged = all(torch.equal(parameters[name],p) for name,p in model.named_parameters())
    assert unchanged and file_hash(checkpoint) == original_hash
    model.source_stage = 4
    model.selected_slots.copy_(saved_slots)
    on, off = metrics['validation_sources'], metrics['source_off']
    report = dict(
        checkpoint=str(checkpoint), checkpoint_sha256=original_hash, device='cpu',
        config=dict(seq_len=length,pred_len=horizon,enc_in=channels,features='M',batch_size=32,inverse=False),
        checkpoint_metadata_keys=metadata_keys,
        source_stage_serialized='source_stage' in state,
        historical_stage_note='source_stage is a Python config attribute, not a state_dict tensor. Historical runtime stage cannot be proved from weights alone.',
        saved_source_state_evaluated_with_stage_4=saved_gate,
        validation_source_state=calibrated_gate, validation_windows=windows,
        test_windows=len(test_data), forecast_shape=list(truth.shape),
        metric_method='utils.metrics.MSE/MAE on concatenated float32 predictions/targets, all test windows/horizons/channels; loader standardization, inverse=False',
        metrics=metrics,
        source_on_minus_off=dict(mse=on['mse']-off['mse'],mae=on['mae']-off['mae']),
        source_on_relative_mse_improvement_pct=100*(off['mse']-on['mse'])/off['mse'],
        prediction_on_off_max_abs_difference=float(np.max(np.abs(arrays['validation_sources']-arrays['source_off']))),
        saved_vs_reselected_max_abs_difference=float(np.max(np.abs(arrays['saved_sources']-arrays['validation_sources']))),
        learned_parameters_unchanged=unchanged, checkpoint_file_unchanged=True,
        selection_uses_validation_histories_only=True,
        per_channel_metrics={mode:dict(mse=((pred-truth)**2).mean((0,1)).tolist(),mae=np.abs(pred-truth).mean((0,1)).tolist()) for mode,pred in arrays.items()})
    options.output.parent.mkdir(parents=True,exist_ok=True)
    options.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
