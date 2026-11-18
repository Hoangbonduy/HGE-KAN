"""Frozen-checkpoint source-selection and mixing diagnostics on ETTh1 CPU."""
import argparse
import csv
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


def choose_sources(validation_gain, per_horizon=False):
    # Input [C,S,H], always derived exclusively from validation targets.
    score = validation_gain if per_horizon else validation_gain.mean(-1)
    best, slot = score.max(dim=1)
    return torch.where(best > 0, slot, torch.full_like(slot, -1))


def gather_forecast(own, pairs, selection):
    # own [B,C,H], pairs [B,C,S,H]. -1 means destination-only at that point.
    if selection.ndim == 1:
        selection = selection[:,None].expand(-1, own.shape[-1])
    candidates = torch.cat((own.unsqueeze(2), pairs), dim=2)
    index = (selection+1)[None,:,None,:].expand(own.shape[0],-1,1,-1)
    return candidates.gather(2,index).squeeze(2)


class Statistics:
    def __init__(self):
        self.count = 0
        self.values = {}

    def add(self, own, pairs, target):
        own, pairs, target = own.double(), pairs.double(), target.double()
        off_error = (own-target).square()
        on_error = (pairs-target.unsqueeze(2)).square()
        delta = pairs-own.unsqueeze(2)
        arrays = dict(off_mse=off_error, on_mse=on_error,
                      delta_abs=delta.abs(), delta_sq=delta.square(), own_sq=own.square())
        for key,value in arrays.items():
            summed = value.sum(0)
            self.values[key] = self.values.get(key, torch.zeros_like(summed)) + summed
        maximum = delta.abs().amax(0)
        self.values['delta_max'] = torch.maximum(self.values.get('delta_max', maximum), maximum)
        self.count += own.shape[0]

    def finish(self):
        result = {k:v/self.count if k != 'delta_max' else v for k,v in self.values.items()}
        result['gain'] = result['off_mse'].unsqueeze(1)-result['on_mse']
        return result


def collect(model, loader, choices=None):
    stats = Statistics()
    predictions = {name:[] for name in choices or {}}
    truth = []
    with torch.no_grad():
        for batch_id, (x,y,xm,ym) in enumerate(loader):
            x, target = x.float(), y[:,-model.pred_len:].float().transpose(1,2)
            history = model.normalized_history(x)
            pairs, _, _, _ = model.pair_forecasts(history)
            own = model.normalize_layer(model.forecast_head(history).transpose(1,2), 'denorm').transpose(1,2)
            assert torch.isfinite(pairs).all() and torch.isfinite(own).all()
            if batch_id == 0:
                # Verify vectorized pair forecasts against the actual selected-source path.
                actual = model(x, xm.float(), None, ym.float()).transpose(1,2)
                expected = gather_forecast(own,pairs,model.selected_slots)
                torch.testing.assert_close(actual,expected)
            stats.add(own,pairs,target)
            for name,choice in (choices or {}).items():
                prediction = own if choice is None else gather_forecast(own,pairs,choice)
                predictions[name].append(prediction.transpose(1,2).numpy())
            if choices:
                truth.append(target.transpose(1,2).numpy())
    result = stats.finish()
    metrics = {}
    if choices:
        target = np.concatenate(truth)
        for name,parts in predictions.items():
            prediction = np.concatenate(parts)
            metrics[name] = dict(mse=float(MSE(prediction,target)),mae=float(MAE(prediction,target)))
        result['prediction_shape'] = list(target.shape)
    return result,metrics


def write_csv(path,rows):
    with path.open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/v1/checkpoint.pth')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'logs/v1_selection_diagnostics')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    checkpoint = args.checkpoint.resolve()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    state = state.get('state_dict',state.get('model_state_dict',state))
    if all(k.startswith('module.') for k in state):
        state = {k[7:]:v for k,v in state.items()}
    horizon,length = state['forecast_head.weight'].shape
    channels = state['normalize_layer.affine_weight'].numel()
    cfg = SimpleNamespace(enc_in=channels,seq_len=length,pred_len=horizon,label_len=0,
        source_stage=4,data='ETTh1',root_path=str(ROOT/'dataset'),data_path='ETTh1.csv',
        features='M',target='OT',embed='timeF',freq='h',seasonal_patterns='Monthly',
        task_name='long_term_forecast',batch_size=32,num_workers=0,augmentation_ratio=0)
    csv_path = ROOT/'dataset/ETTh1.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open() as file:
        names = next(csv.reader(file))[1:]
    model = Model(cfg).cpu().eval()
    model.load_state_dict(state,strict=True)
    assert model.source_stage == 4 and (model.selected_slots >= 0).all()
    frozen = {k:v.clone() for k,v in model.state_dict().items()}
    _,val_loader = data_provider(cfg,'val')
    print('Measuring every source pair on validation...',flush=True)
    val,_ = collect(model,val_loader)
    # Freeze both validation-derived choices BEFORE accessing test targets.
    fixed = choose_sources(val['gain'])
    per_horizon = choose_sources(val['gain'],per_horizon=True)
    old = model.selected_slots.clone()
    mixed_sign = (val['gain'].amax(-1)>1e-8)&(val['gain'].amin(-1)<-1e-8)
    choices = dict(source_off=None,checkpoint_kan_source=old,validation_measured_fixed=fixed)
    if mixed_sign.any():
        choices['validation_measured_per_horizon'] = per_horizon
    print('Frozen validation selections:',fixed.tolist(),flush=True)
    _,test_loader = data_provider(cfg,'test')
    print('Evaluating frozen choices and pair effects on test...',flush=True)
    test,metrics = collect(model,test_loader,choices)
    pair_rows, horizon_rows, destinations = [],[],[]
    alpha = model.mixer.alpha.detach()
    weights = alpha.tanh()
    for i in range(channels):
        slot = int(fixed[i])
        oldslot = int(old[i])
        bestgain = float(val['gain'][i].mean(-1).max())
        actual_source = names[int(model.mixer.source_indices[i,slot])] if slot>=0 else 'SELF'
        destinations.append(dict(destination=names[i],checkpoint_source=names[int(model.mixer.source_indices[i,oldslot])],
            measured_source=actual_source,selected_slot=slot,best_validation_gain=bestgain,
            validation_off_mse=float(val['off_mse'][i].mean()),
            validation_chosen_mse=float(val['on_mse'][i,slot].mean()) if slot>=0 else float(val['off_mse'][i].mean()),
            test_gain_fixed=float(test['gain'][i,slot].mean()) if slot>=0 else 0.,
            per_horizon_self_count=int((per_horizon[i]<0).sum())))
        for s in range(channels-1):
            j = int(model.mixer.source_indices[i,s])
            vg,tg = val['gain'][i,s],test['gain'][i,s]
            row = dict(destination=names[i],source=names[j],alpha=float(alpha[i,s]),tanh_weight=float(weights[i,s]),
                selected_checkpoint=s==oldslot,selected_measured_fixed=s==slot,
                val_gain=float(vg.mean()),test_gain=float(tg.mean()),
                val_positive_horizons=int((vg>0).sum()),val_negative_horizons=int((vg<0).sum()),
                val_positive_test_negative_horizons=int(((vg>0)&(tg<0)).sum()),
                val_delta_mae=float(val['delta_abs'][i,s].mean()),test_delta_mae=float(test['delta_abs'][i,s].mean()),
                val_delta_rms=float(val['delta_sq'][i,s].mean().sqrt()),test_delta_rms=float(test['delta_sq'][i,s].mean().sqrt()),
                val_delta_max=float(val['delta_max'][i,s].max()),test_delta_max=float(test['delta_max'][i,s].max()),
                test_delta_rms_over_own_rms=float((test['delta_sq'][i,s].mean()/test['own_sq'][i].mean().clamp_min(1e-30)).sqrt()))
            pair_rows.append(row)
            for h in range(horizon):
                horizon_rows.append(dict(destination=names[i],source=names[j],horizon=h+1,
                    tanh_weight=float(weights[i,s]),val_gain=float(vg[h]),test_gain=float(tg[h]),
                    val_mse_off=float(val['off_mse'][i,h]),test_mse_off=float(test['off_mse'][i,h]),
                    val_mse_on=float(val['on_mse'][i,s,h]),test_mse_on=float(test['on_mse'][i,s,h]),
                    val_delta_mae=float(val['delta_abs'][i,s,h]),test_delta_mae=float(test['delta_abs'][i,s,h]),
                    val_delta_rms=float(val['delta_sq'][i,s,h].sqrt()),test_delta_rms=float(test['delta_sq'][i,s,h].sqrt()),
                    selected_by_validation_horizon=int(per_horizon[i,h])==s))
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in frozen.items())
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
    off=metrics['source_off']
    report = dict(checkpoint=str(checkpoint),checkpoint_sha256=digest,device='cpu',
        seq_len=length,pred_len=horizon,features='M',inverse=False,validation_windows=val_loader.dataset.__len__(),
        test_windows=test_loader.dataset.__len__(),metric_definition='Same repo MSE/MAE: global float32 NumPy mean across windows,horizon,channels on loader-standardized data.',
        gain_definition='MSE source_off minus MSE source_on; positive means source helps. Not shuffled-source gain.',
        selection_rule='One source per destination fixed from full validation mean gain; fall back to own history when maximum gain <= 0.',
        choices_frozen_before_test=True,test_labels_used_for_selection=False,
        checkpoint_and_all_state_unchanged=True,
        metrics=metrics,delta_vs_off={name:{key:value[key]-off[key] for key in ('mse','mae')} for name,value in metrics.items()},
        destinations=destinations,pairs_with_mixed_validation_gain_sign=int(mixed_sign.sum()),
        val_positive_test_negative_pair_horizons=int(((val['gain']>0)&(test['gain']<0)).sum()),
        val_positive_pair_horizons=int((val['gain']>0).sum()),
        horizon_choices=per_horizon.tolist(),
        caveat='Positive-to-negative gain changes are observed validation/test differences, not proof of temporal drift or statistical significance. Overlapping windows are correlated.')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.output_dir/'pair_effects.csv',pair_rows)
    write_csv(args.output_dir/'horizon_effects.csv',horizon_rows)
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('metrics','destinations','pairs_with_mixed_validation_gain_sign','val_positive_test_negative_pair_horizons','val_positive_pair_horizons')},indent=2),flush=True)
    print('Report:',args.output_dir/'report.json')


if __name__ == '__main__':
    main()
