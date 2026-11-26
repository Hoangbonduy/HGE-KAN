"""Compare source selection using already-realized gains at two time scales."""

import argparse
import json
from pathlib import Path

import numpy as np

HORIZON = 24
NAMES = ("short_24", "long_96", "two_scales")


def load_candidates(path):
    with np.load(path) as data:
        return data["delta"], data["mse_c"], data["source_indices"]


def trailing_means(origins, delta):
    # A window starting at u is observable at t after its last truth hour u+23.
    end = np.searchsorted(origins + HORIZON, origins, side="right")
    cumulative = np.concatenate((np.zeros_like(delta[:1]), np.cumsum(delta, axis=0)))
    scores = []
    for length in (24, 96):
        start = np.maximum(end - length, 0)
        count = (end - start)[:, None, None]
        total = cumulative[end] - cumulative[start]
        scores.append(np.divide(total, count, out=np.zeros_like(total), where=count > 0))
    return scores


def best_source(scores, delta):
    slot = scores.argmax(axis=-1)
    selected = slot[..., None]
    return slot, np.take_along_axis(scores, selected, axis=-1)[..., 0], np.take_along_axis(delta, selected, axis=-1)[..., 0]


def select_threshold(scores, gains):
    # Try every distinct decision reached by a strict greater-than threshold.
    flat_scores = scores.ravel()
    order = np.argsort(-flat_scores, kind="stable")
    ordered = flat_scores[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
    total_gain = np.r_[0., np.cumsum(gains.ravel()[order])[ends]]
    thresholds = np.r_[ordered[0], ordered[ends[:-1] + 1], np.nextafter(ordered[-1], -np.inf)]
    return float(thresholds[total_gain.argmax()])


def measure(score, gain, baseline, threshold):
    use_source = score > threshold
    return {
        "mse": float((baseline - np.where(use_source, gain, 0.)).mean()),
        "source_use_percent": float(100 * use_source.mean()),
    }, use_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.oracle_dir
    val_delta, val_c, sources = load_candidates(root / "val_deltas.npz")
    test_delta, test_c, test_sources = load_candidates(root / "test_deltas.npz")
    np.testing.assert_array_equal(sources, test_sources)
    assert val_delta.shape == test_delta.shape == (2785, 7, 6)
    assert val_c.shape == test_c.shape == (2785, 7)

    # Preserve the actual ETTh1 origins, including the gap between scored splits.
    val_origins = 12 * 30 * 24 + np.arange(len(val_delta))
    test_origins = 16 * 30 * 24 + np.arange(len(test_delta))
    origins = np.r_[val_origins, test_origins]
    assert np.all(np.diff(origins) > 0)
    delta = np.concatenate((val_delta, test_delta))
    baseline = np.concatenate((val_c, test_c))
    short, long = trailing_means(origins, delta)
    cutoff = len(val_delta) // 2
    end_fit = np.searchsorted(val_origins + HORIZON, val_origins[cutoff], side="right")
    calibrate = slice(cutoff, len(val_delta))
    test = slice(len(val_delta), None)
    design = np.stack((np.ones_like(short), short, long), axis=-1)
    fitted, _, _, _ = np.linalg.lstsq(design[:end_fit].reshape(-1, 3),
                                     delta[:end_fit].reshape(-1), rcond=None)

    report = {
        "validation_fit_windows": int(end_fit),
        "validation_threshold_windows": len(val_delta) - cutoff,
        "test_windows": len(test_delta),
        "label_hours": [1, HORIZON],
        "two_scale_intercept_short_long": fitted.tolist(),
        "validation_threshold_split_mse_c": float(baseline[calibrate].mean()),
        "test_mse_c": float(test_c.mean()),
        "test_mse_oracle": float((test_c - np.maximum(test_delta.max(axis=-1), 0)).mean()),
        "results": {},
    }
    choices = {}
    for name, score in zip(NAMES, (short, long, design @ fitted)):
        slot, highest, gain = best_source(score, delta)
        threshold = select_threshold(highest[calibrate], gain[calibrate])
        val_result, _ = measure(highest[calibrate], gain[calibrate], baseline[calibrate], threshold)
        test_result, use_source = measure(highest[test], gain[test], baseline[test], threshold)
        assert val_result["mse"] <= report["validation_threshold_split_mse_c"] + 1e-12
        assert test_result["mse"] >= report["test_mse_oracle"] - 1e-12
        picks = np.where(use_source, sources[np.arange(sources.shape[0]), slot[test]], -1)
        assert np.all(picks != np.arange(sources.shape[0]))
        choices[name] = picks
        report["results"][name] = {
            "threshold": threshold, "threshold_validation": val_result, "test": test_result,
        }
    np.savez_compressed(root / "realized_gain_gate_decisions.npz", **choices)
    text = json.dumps(report, indent=2)
    (root / "realized_gain_gate_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
