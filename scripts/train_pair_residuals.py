"""Fit source-only residual Linear heads while freezing an HGE-KAN checkpoint."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PrimitiveAdam(torch.optim.Optimizer):
    """Standard Adam equations without DirectML's unsupported lerp operator."""
    def __init__(self, params, lr=0.001, betas=(0.9,0.999), eps=1e-8):
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1,beta2=group['betas']
            for parameter in group['params']:
                if parameter.grad is None: continue
                state=self.state[parameter]
                if not state:
                    state.update(step=0,m=torch.zeros_like(parameter),v=torch.zeros_like(parameter))
                state['step']+=1
                grad=parameter.grad
                state['m'].mul_(beta1).add_(grad,alpha=1-beta1)
                state['v'].mul_(beta2).add_(grad.square(),alpha=1-beta2)
                denominator=state['v'].sqrt()/(1-beta2**state['step'])**0.5+group['eps']
                update=state['m']/denominator*(-group['lr']/(1-beta1**state['step']))
                parameter.add_(update)


def gpu_device(backend):
    if backend in ('auto', 'cuda') and torch.cuda.is_available():
        return torch.device('cuda:0'), torch.cuda.get_device_name(0), 'cuda'
    if backend == 'cuda':
        raise RuntimeError('CUDA GPU unavailable; CPU fallback is disabled.')
    try:
        import torch_directml
    except ImportError as exc:
        raise RuntimeError('No CUDA GPU and torch-directml is not installed; CPU fallback is disabled.') from exc
    if not torch_directml.is_available():
        raise RuntimeError('DirectML GPU unavailable; CPU fallback is disabled.')
    device = torch_directml.device(0)
    name = torch_directml.device_name(0).rstrip('\x00')
    if any(word in name.lower() for word in ('basic render', 'software', 'warp')):
        raise RuntimeError('Software DirectML adapter is not an accepted GPU.')
    # Fail on unsupported operators instead of silently computing them on CPU.
    warnings.filterwarnings('error', message='.*fall back.*CPU.*')
    warnings.filterwarnings('error', message='.*fallback.*CPU.*')
    probe = nn.Linear(4, 2).to(device)
    probe(torch.ones(3, 4, device=device)).square().mean().backward()
    return device, name, 'directml'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/v1/checkpoint.pth')
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--prepared-data', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'logs/v1_pair_residual_linear')
    parser.add_argument('--backend', choices=['auto', 'cuda', 'directml'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--train-epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=2021)
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device, adapter, backend = gpu_device(args.backend)
    print(f'GPU backend={backend}; adapter={adapter}; device={device}; torch={torch.__version__}', flush=True)
    from models.HGE_KAN_2 import Model
    if args.prepared_data is None:
        from data_provider.data_factory import data_provider

    checkpoint = args.checkpoint.resolve()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = state.get('state_dict', state.get('model_state_dict', state))
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    h, length = state['forecast_head.weight'].shape
    c = state['normalize_layer.affine_weight'].numel()
    cfg = SimpleNamespace(enc_in=c, seq_len=length, pred_len=h, label_len=0, source_stage=4,
        data='ETTh1', root_path=str(root/'dataset'), data_path='ETTh1.csv', features='M', target='OT',
        embed='timeF', freq='h', seasonal_patterns='Monthly', task_name='long_term_forecast',
        batch_size=args.batch_size, num_workers=0, augmentation_ratio=0)
    prepared = np.load(args.prepared_data) if args.prepared_data else None
    if prepared is None:
        with (root/'dataset/ETTh1.csv').open() as file:
            names = next(csv.reader(file))[1:]
    else:
        names = prepared['names'].tolist()
    source = names.index('OT'); dests = [names.index('MUFL'), names.index('HUFL')]
    pair_names = ['OT -> MUFL', 'OT -> HUFL']
    model = Model(cfg).eval()
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    frozen = {key: value.clone() for key, value in model.state_dict().items()}
    model.to(device)
    heads = nn.ModuleList([nn.Linear(length, h) for _ in dests]).to(device)
    for head in heads:
        nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
    assert not any(p.requires_grad for p in model.parameters())
    optimizers = [PrimitiveAdam(head.parameters(),lr=args.learning_rate) if backend=='directml'
        else torch.optim.Adam(head.parameters(),lr=args.learning_rate,foreach=False) for head in heads]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def cache(split):
        if prepared is None:
            dataset, _ = data_provider(cfg, split)
        else:
            values = prepared[split]
            class PreparedDataset(torch.utils.data.Dataset):
                def __len__(self): return len(values)-length-h+1
                def __getitem__(self,index):
                    return values[index:index+length],values[index+length:index+length+h],np.zeros(1),np.zeros(1)
            dataset = PreparedDataset()
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        chunks = [[] for _ in range(5)]
        baseline = np.zeros((2, 2), dtype=np.float64)
        for x,y,_,_ in loader:
            x = x.float().to(device); target = y[:,-h:].float().to(device).transpose(1,2)
            history = model.normalized_history(x)
            own_norm = model.forecast_head(history)
            # Each head reads ONLY the source's normalized history.
            features = history[:,source,:]
            own = torch.stack([own_norm[:,d,:] for d in dests], dim=1)
            norm = model.normalize_layer
            # RevIN inverse is affine in the normalized prediction, using destination statistics.
            scales = torch.stack([norm.stdev[:,0,d]/(norm.affine_weight[d]+norm.eps**2) for d in dests],dim=1).unsqueeze(-1)
            shifts = torch.stack([norm.mean[:,0,d]-norm.affine_bias[d]*norm.stdev[:,0,d]/(norm.affine_weight[d]+norm.eps**2) for d in dests],dim=1).unsqueeze(-1)
            truth = torch.stack([target[:,d,:] for d in dests], dim=1)
            own_denorm = own*scales+shifts
            # Compare frozen own + destination statistics against the repository's actual path.
            direct_own = model.normalize_layer(own_norm.transpose(1,2),'denorm').transpose(1,2)
            direct_own = torch.stack([direct_own[:,d,:] for d in dests],dim=1)
            torch.testing.assert_close(own_denorm.cpu(), direct_own.cpu(), rtol=1e-5, atol=1e-6)
            pairs,_,_,_ = model.pair_forecasts(history)
            current = torch.stack([pairs[:,d,int((model.mixer.source_indices[d].cpu()==source).nonzero()[0]),:] for d in dests],dim=1)
            baseline[:,0] += (own_denorm-truth).square().sum((0,2)).cpu().numpy()
            baseline[:,1] += (current-truth).square().sum((0,2)).cpu().numpy()
            for store,tensor in zip(chunks,(features,own,scales,shifts,truth)):
                store.append(tensor.cpu())
        tensors = [torch.cat(values) for values in chunks]
        print(f'Cached {split}: {len(dataset)} windows on {backend}; baseline={baseline/(len(dataset)*h)}', flush=True)
        return TensorDataset(*tensors), baseline/(len(dataset)*h)

    train, _ = cache('train')
    val, val_baselines = cache('val')
    train_loader = DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0,
        generator=torch.Generator().manual_seed(args.seed))

    @torch.no_grad()
    def evaluate(dataset):
        sums = np.zeros(2,dtype=np.float64)
        for batch in DataLoader(dataset,batch_size=args.batch_size,shuffle=False):
            features,own,scale,shift,truth = [v.to(device) for v in batch]
            for p,head in enumerate(heads):
                # Add correction BEFORE denormalization with destination's RevIN stats.
                prediction = (own[:,p,:]+head(features))*scale[:,p,:]+shift[:,p,:]
                sums[p] += (prediction-truth[:,p,:]).square().sum().item()
        return sums/(len(dataset)*h)

    initial = evaluate(val)
    np.testing.assert_allclose(initial,val_baselines[:,0],rtol=1e-5,atol=1e-7)
    # Report the fitted heads, rather than silently replacing them with the
    # zero-correction baseline when all learned epochs are worse than Own.
    best = np.full(2,np.inf); best_epoch = [0,0]; stale = [0,0]
    best_states = [{key:v.detach().cpu().clone() for key,v in head.state_dict().items()} for head in heads]
    history_rows = []
    for epoch in range(1,args.train_epochs+1):
        started = time.monotonic(); train_sums = np.zeros(2); active = [v<args.patience for v in stale]
        if not any(active): break
        for batch in train_loader:
            features,own,scale,shift,truth = [v.to(device) for v in batch]
            for p,(head,optimizer) in enumerate(zip(heads,optimizers)):
                if not active[p]: continue
                optimizer.zero_grad(set_to_none=True)
                prediction = (own[:,p,:]+head(features))*scale[:,p,:]+shift[:,p,:]
                loss = (prediction-truth[:,p,:]).square().mean()
                if not torch.isfinite(loss).item(): raise RuntimeError('Nonfinite loss')
                loss.backward(); optimizer.step()
                train_sums[p] += loss.item()*len(features)
        measured = evaluate(val)
        for p,head in enumerate(heads):
            if not active[p]: continue
            if measured[p] < best[p]:
                best[p] = measured[p]; best_epoch[p] = epoch; stale[p] = 0
                best_states[p] = {key:v.detach().cpu().clone() for key,v in head.state_dict().items()}
            else: stale[p] += 1
            history_rows.append(dict(epoch=epoch,pair=pair_names[p],train_mse=train_sums[p]/len(train),
                validation_mse=float(measured[p]),best_validation_mse=float(best[p]),patience_used=stale[p]))
        print(f'Epoch {epoch:03d} ({time.monotonic()-started:.1f}s) val={measured.tolist()} best={best.tolist()} best_epoch={best_epoch} patience={stale}',flush=True)
        write_csv(args.output_dir/'training_history.csv',history_rows)
    for p,head in enumerate(heads): head.load_state_dict(best_states[p])
    val_final = evaluate(val)
    np.testing.assert_allclose(val_final,best,rtol=1e-5,atol=1e-7)
    # Test is read only AFTER the train/validation model selection is complete.
    test, test_baselines = cache('test')
    test_final = evaluate(test)
    rows = []
    for split,baselines,residual in [('validation',val_baselines,val_final),('test',test_baselines,test_final)]:
        for p in range(2):
            rows.append(dict(split=split,pair=pair_names[p],mse_own=float(baselines[p,0]),
                mse_current_mixer=float(baselines[p,1]),mse_residual_linear=float(residual[p]),
                gain_vs_own=float(baselines[p,0]-residual[p]),gain_vs_mixer=float(baselines[p,1]-residual[p]),
                best_epoch=best_epoch[p]))
    assert not any(p.grad is not None for p in model.parameters())
    assert all(torch.equal(value,model.state_dict()[key].cpu()) for key,value in frozen.items())
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
    torch.save(dict(residual_states=best_states,pairs=pair_names,checkpoint_sha256=digest,
        config=vars(cfg),best_epoch=best_epoch), args.output_dir/'residual_heads.pth')
    report = dict(checkpoint=str(checkpoint),checkpoint_sha256=digest,backend=backend,adapter=adapter,
        device=str(device),torch_version=torch.__version__,source_stage=4,selected_slots=state['selected_slots'].tolist(),
        config=vars(cfg),training=dict(epochs=args.train_epochs,learning_rate=args.learning_rate,
        patience=args.patience,seed=args.seed,batch_size=args.batch_size,initialization='zero',
        objective='MSE on loader-standardized targets after destination RevIN denorm',
        optimizer='Adam; independent Linear(512,96,bias=True) for each source-destination pair'),
        train_windows=len(train),validation_windows=len(val),test_windows=len(test),
        checkpoint_and_own_state_unchanged=True,own_gradients_absent=True,
        initial_zero_correction_validation_mse=initial.tolist(),
        selected_by='lowest validation MSE among fitted epochs per pair; zero-correction baseline reported separately; test never used for selection',results=rows)
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    write_csv(args.output_dir/'comparison.csv',rows)
    markdown = ['# Frozen Own + source-only residual Linear', '',
        f'GPU: {adapter} ({backend}); frozen checkpoint SHA-256: `{digest}`.', '',
        '| Split | Pair | MSE Own | MSE current mixer | MSE residual Linear | Best epoch |',
        '|---|---|---:|---:|---:|---:|']
    for row in rows:
        markdown.append(f"| {row['split']} | {row['pair']} | {row['mse_own']:.9f} | {row['mse_current_mixer']:.9f} | {row['mse_residual_linear']:.9f} | {row['best_epoch']} |")
    (args.output_dir/'summary.md').write_text('\n'.join(markdown)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    print('RESULTS:',args.output_dir/'summary.md',flush=True)


if __name__ == '__main__':
    main()
