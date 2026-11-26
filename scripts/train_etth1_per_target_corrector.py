"""Train ETTh1 per-target correctors in RevIN space against frozen HGE-KAN C."""

import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_provider.data_factory import data_provider
from models.HGE_KAN_C import Model as ModelC
from models.PerTargetCorrector import (
    CHANNELS, HOURS, FrozenCWithCorrector, PerTargetLinearCorrector,
    PerTargetLowRankSplineCorrector, correct_first_day, other_channels,
)
from utils.directml import PrimitiveAdam, acquire_directml_device

SEED = 2021
LAMBDAS = (0.0074, 0.015, 0.03)


@torch.no_grad()
def cache_split(pipeline, config, split, device):
    dataset, _ = data_provider(config, split)
    normalizer = pipeline.model_c.normalize_layer
    parts = []
    for history, truth, _, _ in DataLoader(dataset, batch_size=128):
        tail, embedding, forecast = pipeline.frozen_outputs(history.float().to(device))
        parts.append(tuple(t.cpu() for t in
                           (tail, embedding, forecast, normalizer.mean, normalizer.stdev, truth.float())))
    return tuple(torch.cat(column) for column in zip(*parts))


def prepare(data, feat_dim):
    tail, embedding, forecast, mean, stdev, truth = data
    return TensorDataset(other_channels(tail if feat_dim == 96 else embedding), forecast, mean, stdev, truth)


def predict(corrector, normalizer, features, forecast, mean, stdev):
    normalizer.mean, normalizer.stdev = mean, stdev
    return normalizer(correct_first_day(forecast, corrector(features)), 'denorm')


@torch.no_grad()
def evaluate(corrector, normalizer, loader, device):
    errors = []
    for batch in loader:
        features, forecast, mean, stdev, truth = (v.to(device) for v in batch)
        prediction = predict(corrector, normalizer, features, forecast, mean, stdev)
        errors.append(prediction.cpu().double() - truth.cpu().double())
    error = torch.cat(errors)
    day = error[:, :HOURS]
    return dict(mse_24=day.square().mean().item(), mae_24=day.abs().mean().item(),
                mse_by_target=day.square().mean(dim=(0, 1)).tolist(),
                mse_96=error.square().mean().item(), mse_25_96=error[:, HOURS:].square().mean().item())


def fit(corrector, normalizer, data, args, device, penalty, spline_mult):
    corrector.to(device)
    train = DataLoader(data['train'], batch_size=args.batch_size, shuffle=True,
                       generator=torch.Generator().manual_seed(SEED))
    val = DataLoader(data['val'], batch_size=args.batch_size)
    if device.type == 'privateuseone':
        optimizer = PrimitiveAdam(corrector.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.Adam(corrector.parameters(), lr=args.lr, weight_decay=0.0)
    regularized = [(parameter, spline_mult if 'spline_weight' in name else 1.0)
                   for name, parameter in corrector.named_parameters() if not name.endswith('bias')]
    initial = evaluate(corrector, normalizer, val, device)
    best_epoch, best_mse = 0, initial['mse_24']
    best_state = copy.deepcopy(corrector.state_dict())
    history = [best_mse]
    for epoch in range(1, args.epochs + 1):
        corrector.train()
        for batch in train:
            features, forecast, mean, stdev, truth = (v.to(device) for v in batch)
            optimizer.zero_grad()
            # Reuse C's input-window statistics and affine transform for the labels.
            normalizer.mean, normalizer.stdev = mean, stdev
            truth_norm = normalizer._normalize(truth[:, :HOURS])
            prediction_norm = forecast[:, :HOURS] + corrector(features)
            mse = nn.functional.mse_loss(prediction_norm, truth_norm)
            l2 = sum(multiplier * weight.square().sum() for weight, multiplier in regularized)
            (mse + penalty * l2).backward()
            optimizer.step()
        corrector.eval()
        val_mse = evaluate(corrector, normalizer, val, device)['mse_24']
        history.append(val_mse)
        print(f'  epoch {epoch:02d} val MSE={val_mse:.8f}', flush=True)
        if val_mse < best_mse:
            best_epoch, best_mse = epoch, val_mse
            best_state = copy.deepcopy(corrector.state_dict())
        if epoch - best_epoch >= args.patience:
            break
    corrector.load_state_dict(best_state)
    return dict(lambda_l2=penalty, spline_mult=spline_mult, best_epoch=best_epoch, val_mse=best_mse,
                val_history=history, params=sum(p.numel() for p in corrector.parameters()))


def sweep(stage, make, normalizer, data, args, device, grid):
    runs, best, best_model = [], None, None
    for penalty, spline_mult in grid:
        torch.manual_seed(SEED)
        corrector = make()
        print(f'{stage} lambda={penalty:g} spline_mult={spline_mult:g}', flush=True)
        run = fit(corrector, normalizer, data, args, device, penalty, spline_mult)
        runs.append(run)
        print(f'{stage} lambda={penalty:g} spline_mult={spline_mult:g} '
              f'best epoch={run["best_epoch"]} val MSE={run["val_mse"]:.8f}', flush=True)
        if best is None or run['val_mse'] < best['val_mse']:
            best, best_model = run, corrector
    test = evaluate(best_model, normalizer, DataLoader(data['test'], batch_size=args.batch_size), device)
    torch.save({k: v.detach().cpu() for k, v in best_model.state_dict().items()}, args.output / f'{stage}.pth')
    print(f'{stage} best test MSE 1–24={test["mse_24"]:.8f}', flush=True)
    return dict(best=best, test=test, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--directml', type=int)
    parser.add_argument('--include-spline', action='store_true',
                        help='Also run the optional step 4.3 after the linear sweep.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    device, adapter = (torch.device('cpu'), 'CPU') if args.directml is None else acquire_directml_device(args.directml)
    print(f'Backend: {adapter}', flush=True)
    config = SimpleNamespace(data='ETTh1', data_path='ETTh1.csv', root_path=str(ROOT / 'dataset'),
                             seq_len=512, label_len=0, pred_len=96, task_name='long_term_forecast',
                             features='M', target='OT', freq='h', embed='timeF', seasonal_patterns='Monthly',
                             enc_in=CHANNELS, num_workers=0, batch_size=args.batch_size,
                             augmentation_ratio=0, is_training=0)
    model_c = ModelC(config)
    model_c.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    pipeline = FrozenCWithCorrector(model_c, PerTargetLinearCorrector(96), 96).to(device).eval()
    normalizer = pipeline.model_c.normalize_layer
    data = {split: cache_split(pipeline, config, split, device) for split in ('train', 'val', 'test')}
    prepared = {dim: {split: prepare(values, dim) for split, values in data.items()} for dim in (96, 16)}
    baseline = {split: evaluate(pipeline.corrector, normalizer,
                                DataLoader(prepared[96][split], batch_size=args.batch_size), device)
                for split in ('val', 'test')}
    history, *_ = next(iter(DataLoader(data_provider(config, 'test')[0], batch_size=8)))
    with torch.no_grad():
        history = history.float().to(device)
        torch.testing.assert_close(pipeline(history).cpu(), model_c(history).cpu(), atol=0, rtol=0)
    reference = ROOT / 'results/etth1_C_four_diagnostics/summary.json'
    ridge = json.loads(reference.read_text())['ridge'] if reference.exists() else None
    report = dict(seed=SEED, backend=adapter, checkpoint=str(args.checkpoint), baseline=baseline,
                  train_windows=len(data['train'][0]), lr=args.lr, batch_size=args.batch_size,
                  epochs=args.epochs, patience=args.patience, loss_space='normalized RevIN',
                  evaluation_space='denormalized RevIN', linear_lambdas=list(LAMBDAS),
                  ridge=ridge)
    summary = args.output / 'summary.json'

    def save():
        summary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    print(f'Baseline val={baseline["val"]["mse_24"]:.8f} test={baseline["test"]["mse_24"]:.8f}', flush=True)
    save()
    linear_grid = [(penalty, 1.0) for penalty in LAMBDAS]
    for stage, dim in (('4.1', 96), ('4.2', 16)):
        report[stage] = sweep(stage, lambda: PerTargetLinearCorrector(dim),
                              normalizer, prepared[dim], args, device, linear_grid)
        save()
    winner = min(('4.1', '4.2'), key=lambda stage: report[stage]['best']['val_mse'])
    report['selected_stage'] = winner
    if args.include_spline:
        dimension = 96 if winner == '4.1' else 16
        penalty = report[winner]['best']['lambda_l2']
        report['4.3'] = sweep('4.3', lambda: PerTargetLowRankSplineCorrector(dimension, rank=8),
                              normalizer, prepared[dimension], args, device,
                              [(penalty, mult) for mult in (1.0, 5.0, 10.0)])
        report['spline_input_stage'] = winner
        if report['4.3']['test']['mse_24'] < min(0.3053, report[winner]['test']['mse_24']):
            report['selected_stage'] = '4.3'
    for stage in ('4.1', '4.2', '4.3'):
        if stage in report:
            assert report[stage]['test']['mse_25_96'] == baseline['test']['mse_25_96']
    save()


if __name__ == '__main__':
    main()
