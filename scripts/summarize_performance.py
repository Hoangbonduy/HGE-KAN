"""Convert JSONL measurements from the three repos to one CSV; no ML imports."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def summarize(paths):
    runs = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            run = runs.setdefault(event['run_id'], {'epochs': []})
            run['base'] = event
            if event['event'] == 'train_epoch':
                run['epochs'].append(event)
            elif event['event'] == 'inference':
                run['inference'] = event
            elif event['event'] == 'macs':
                run['macs'] = event
    devices = {(r['base']['gpu'], r['base']['cuda_visible_devices']) for r in runs.values()}
    if len(devices) > 1:
        raise ValueError('Mixed GPU identities: keep one physical GPU for this comparison')
    rows = []
    for run_id, run in runs.items():
        b, epochs = run['base'], run['epochs']
        inf, macs = run.get('inference', {}), run.get('macs', {})
        rows.append(dict(seed=b['config'].get('fix_seed', b['config'].get('random_seed', b['config'].get('seed', ''))), run_id=run_id, model=b['model'], dataset=b['dataset'], gpu=b['gpu'],
                         parameters=b['parameters'], parameters_millions=b['parameters']/1e6,
                         supported_ops_millions=macs.get('supported_ops_millions', ''),
                         unsupported_ops=json.dumps(macs.get('unsupported_ops', {})),
                         latency_batch32_ms=inf.get('latency_mean_ms', ''),
                         latency_median_ms=inf.get('latency_median_ms', ''),
                         peak_train_allocated_mib=max((e['peak_allocated_mib'] for e in epochs), default=''),
                         peak_train_reserved_mib=max((e['peak_reserved_mib'] for e in epochs), default=''),
                         epoch_count=len(epochs),
                         train_epoch_mean_seconds=statistics.mean(e['train_epoch_seconds'] for e in epochs) if epochs else '',
                         train_epoch_after_first_mean_seconds=statistics.mean(e['train_epoch_seconds'] for e in epochs[1:]) if len(epochs)>1 else '',
                         complete=bool(epochs and inf),
                         precision='amp' if b['config']['use_amp'] else 'fp32'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+')
    parser.add_argument('--output', default='performance_summary.csv')
    args = parser.parse_args()
    rows = summarize(args.inputs)
    if not rows:
        parser.error('No measurement records found')
    with Path(args.output).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} runs to {args.output}')


if __name__ == '__main__':
    main()
