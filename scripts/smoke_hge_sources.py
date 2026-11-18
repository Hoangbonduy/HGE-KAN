"""Short CPU diagnostic, not a trained-model performance comparison."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-batches', type=int, default=20)
    parser.add_argument('--val-batches', type=int, default=4)
    parser.add_argument('--output', type=Path, default=ROOT/'logs'/'hge_sources_smoke.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    csv = ROOT/'dataset'/'ETTh1.csv'
    if not csv.is_file():
        raise FileNotFoundError(f'Real-data smoke test blocked: {csv}')
    cfg = SimpleNamespace(
        model='HGE_KAN_2', enc_in=7, seq_len=512, pred_len=96, label_len=0,
        source_stage=4, use_gpu=False, gpu_type='cuda', use_multi_gpu=False,
        use_amp=False, task_name='long_term_forecast', data='ETTh1',
        root_path=str(ROOT/'dataset'), data_path='ETTh1.csv', features='M',
        target='OT', embed='timeF', freq='h', seasonal_patterns='Monthly',
        batch_size=32, num_workers=0, augmentation_ratio=0, learning_rate=.001)
    exp = Exp_Long_Term_Forecast(cfg)
    _, train_loader = exp._get_data('train')
    _, val_loader = exp._get_data('val')
    optimizer = exp._select_optimizer()
    model = exp.model
    model.train()
    train_count = 0
    for x, y, xm, ym in train_loader:
        optimizer.zero_grad()
        loss = exp._training_loss(x.float(), xm.float(), None, ym.float(), y[:,-96:].float(), exp._select_criterion())
        if not torch.isfinite(loss):
            raise AssertionError('Nonfinite training loss')
        loss.backward()
        for p in model.parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise AssertionError('Missing/nonfinite gradient')
        optimizer.step()
        train_count += 1
        if train_count >= args.train_batches:
            break
    model.eval()
    records = []
    with torch.no_grad():
        for x, y, _, _ in val_loader:
            x, target = x.float(), y[:, -96:].float()
            scores = model.score_sources(x)
            batch, channels = x.shape[0], x.shape[-1]
            slots = torch.arange(channels-1).view(1,1,-1).expand(batch, channels,-1)
            permutation = (torch.arange(batch) + 1) % batch
            data = model.counterfactual(x, target, slots, permutation)
            records.append(dict(
                scores=scores, real=data['real'], labels=data['gain_target'],
                own=data['own'], truth=target.transpose(1,2).unsqueeze(2)))
            if len(records) >= args.val_batches:
                break
        scores = torch.cat([r['scores'] for r in records])
        real = torch.cat([r['real'] for r in records])
        labels = torch.cat([r['labels'] for r in records])
        own = torch.cat([r['own'] for r in records])
        truth = torch.cat([r['truth'] for r in records])
        # Fix one source per variable using predicted validation gains alone.
        selected_ids = model.select_sources(scores.mean(0))
        chosen = model.selected_slots.clone()
        oracle_slots = labels.mean((0,3)).argmax(-1)
        batch_ids = torch.arange(real.shape[0])[:,None]
        channel_ids = torch.arange(channels)[None,:]
        selected = real[batch_ids, channel_ids, chosen[None,:]].unsqueeze(2)
        oracle = real[batch_ids, channel_ids, oracle_slots[None,:]].unsqueeze(2)
        report = dict(
            dataset=str(csv), split='validation', seq_len=512, pred_len=96,
            device=str(exp.device), train_batches=train_count, val_batches=len(records),
            val_windows=real.shape[0], own_mse=(own-truth).square().mean().item(),
            selected_source_mse=(selected-truth).square().mean().item(),
            oracle_true_gain_mse=(oracle-truth).square().mean().item(),
            gain_regression_mse=(scores-labels).square().mean().item(),
            selected_source_indices=selected_ids.tolist(),
            oracle_source_indices=model.mixer.source_indices.gather(1,oracle_slots[:,None]).squeeze(1).tolist(),
            note='Smoke diagnostic after a few updates. Oracle uses validation future labels only for reporting; it is never used for training or actual selection.')
        for key in ('own_mse','selected_source_mse','oracle_true_gain_mse','gain_regression_mse'):
            if not torch.isfinite(torch.tensor(report[key])):
                raise AssertionError(f'Nonfinite {key}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
