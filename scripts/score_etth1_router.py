"""Compare the first-day ETTh1 router with C and export channel routing counts."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


def read_results(directory):
    return (np.load(directory / "pred.npy").astype(np.float64),
            np.load(directory / "true.npy").astype(np.float64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--train-log", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/ETTh1.csv"))
    args = parser.parse_args()
    with args.dataset.open(newline="", encoding="utf-8") as handle:
        channels = next(csv.reader(handle))[1:]
    pred_c, actual_c = read_results(args.baseline)
    pred_r, actual_r = read_results(args.router)
    np.testing.assert_array_equal(actual_c, actual_r)
    choices = np.load(args.router / "routing_choices.npy")
    n, horizon, width = pred_c.shape
    assert pred_r.shape == actual_r.shape == (n, 96, len(channels))
    assert choices.shape == (n, width)
    assert np.issubdtype(choices.dtype, np.integer)
    assert np.all((choices >= -1) & (choices < width))
    assert np.all(choices != np.arange(width))
    unchanged = np.broadcast_to(choices[:, None, :] == -1, pred_r.shape)
    np.testing.assert_allclose(pred_r[unchanged], pred_c[unchanged], rtol=0, atol=3e-6)
    np.testing.assert_allclose(pred_r[:, 24:], pred_c[:, 24:], rtol=0, atol=3e-6)
    np.testing.assert_allclose((pred_r[:, :24] - pred_c[:, :24]).mean(axis=1), 0, rtol=0, atol=3e-6)
    err_c, err_r = (np.square(actual_r - pred) for pred in (pred_c, pred_r))

    def compare(baseline, router):
        a, b = float(baseline.mean()), float(router.mean())
        return {"C": a, "router": b, "relative_mse_reduction": 1 - b / a}

    log = args.train_log.read_text(encoding="utf-8")
    losses = [(int(epoch), float(loss)) for epoch, loss in re.findall(
        r"Epoch: (\d+), Steps: \d+ \| Train Loss: [\d.]+ Vali Loss: ([\d.]+)", log)]
    best_epoch, best_loss = min(losses, key=lambda record: record[1])
    train_time, = re.findall(r"Training wall time: ([\d.]+) s", log)
    names = ["C", *channels]
    channel_metrics, counts = {}, {}
    for i, target in enumerate(channels):
        channel_metrics[target] = {
            "hours_1_24": compare(err_c[:, :24, i], err_r[:, :24, i]),
            "hours_1_96": compare(err_c[:, :, i], err_r[:, :, i]),
        }
        counts[target] = dict(zip(names, np.bincount(choices[:, i] + 1, minlength=width + 1).tolist()))
    report = {
        "test_windows": n,
        "horizon": horizon,
        "training_seconds": float(train_time),
        "best_epoch": best_epoch,
        "best_validation_mse_hours_1_24": best_loss,
        "epochs_completed": losses[-1][0],
        "overall": {
            "hours_1_24": compare(err_c[:, :24], err_r[:, :24]),
            "hours_1_96": compare(err_c, err_r),
        },
        "by_target": channel_metrics,
        "routing_counts": counts,
        "max_abs_difference_hours_25_96": float(np.abs(pred_r[:, 24:] - pred_c[:, 24:]).max()),
    }
    with (args.router / "routing_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", *names])
        for target, source_counts in counts.items():
            writer.writerow([target, *source_counts.values()])
    text = json.dumps(report, indent=2)
    (args.router / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
