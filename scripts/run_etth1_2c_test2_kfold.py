"""Test 2: train-only blocked K-fold band selection for frozen 1B-fixed."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch

from run_etth1_2c_step2_ridge import (
    BASELINE, BANDS, EVAL_SPLITS, PRIOR, extract, fit_audit, fit_ridge, format_results,
    prediction_errors,
)
from run_etth1_ridge_oracle_96 import (
    BLOCKS, CHANNEL_NAMES, RIDGE_ALPHAS, SOURCES, by_block, choose_ridges, combine_ridges,
    metrics, outside_purge,
)
from train_etth1_3layers import ROOT, acquire_directml_device, data_provider, show_fallback_warnings
from models.HGE_KAN_2c_bands import Model

FOLDS = 5
PURGE = 96
VAL_TARGET = 0.6548
TEST_TARGET = 0.3660
METHODS = {
    "Ridge_low_kfold": (("low",), True),
    "Ridge_high_kfold": (("high",), True),
    "Ridge_both_all": (BANDS, False),
    "Ridge_both_causal_kfold": (BANDS, True),
}
CAUSAL = "Ridge_both_causal_kfold"


def blocked_folds(size, purge=PURGE):
    rows = np.arange(size)
    for holdout in np.array_split(rows, FOLDS):
        fit = outside_purge(rows, holdout, purge)
        contiguous = np.split(fit, np.flatnonzero(np.diff(fit) != 1) + 1)
        longest = max(contiguous, key=len)
        inner_val = longest[-(len(longest) // 5):]
        inner_fit = outside_purge(fit, inner_val, purge)
        if not (len(inner_fit) and len(inner_val)):
            raise ValueError("Insufficient data for the purged inner split.")
        yield holdout, fit, inner_fit, inner_val


def calculate_oof(train):
    """Score held-out 24-hour error reductions in the RevIN-normalized space."""
    size = len(train.residual_norm)
    horizon = train.residual_norm.shape[-1]
    block_size = horizon // len(BLOCKS)
    windows = np.empty(size, dtype=np.int8)
    matrix_shape = (len(CHANNEL_NAMES), len(CHANNEL_NAMES), len(BANDS), len(BLOCKS))
    fold_gains = np.zeros((FOLDS, *matrix_shape), dtype=np.float64)
    fold_alphas = np.zeros_like(fold_gains)
    audit = []
    designs = {(source, band): train.design(((source, band),))
               for source in range(len(CHANNEL_NAMES)) for band in BANDS}
    for fold, (holdout, fit, inner_fit, inner_val) in enumerate(blocked_folds(size, purge=horizon)):
        windows[holdout] = fold
        for target, sources in enumerate(SOURCES):
            residual = train.residual_norm[:, target]
            for source in sources:
                for band_id, band in enumerate(BANDS):
                    design = designs[source, band]
                    _, chosen, _ = choose_ridges(
                        design[inner_fit], residual[inner_fit], design[inner_val], residual[inner_val],
                        np.ones((len(inner_val), 1)),
                    )
                    estimators = [None] * len(RIDGE_ALPHAS)
                    for option in np.unique(chosen):
                        estimators[option] = Ridge(alpha=RIDGE_ALPHAS[option], solver="cholesky").fit(
                            design[fit], residual[fit])
                    delta = combine_ridges(estimators, chosen, design[holdout], block_size)
                    gain = np.square(residual[holdout]) - np.square(residual[holdout] - delta)
                    fold_gains[fold, target, source, band_id] = by_block(gain).mean(axis=0)
                    fold_alphas[fold, target, source, band_id] = [RIDGE_ALPHAS[idx] for idx in chosen]
        audit.append({"fold": fold + 1, "holdout_inclusive": [int(holdout[0]), int(holdout[-1])],
                      "holdout_windows": len(holdout), "fit_windows": len(fit),
                      "inner_fit_windows": len(inner_fit), "inner_val_windows": len(inner_val)})
        print(f"OOF fold {fold + 1}/{FOLDS} complete", flush=True)
    return fold_gains, fold_alphas, windows, audit


def score_final(splits, mask):
    base = {key: by_block(np.square(splits[key].residual)) for key in EVAL_SPLITS}
    errors = {name: {key: value.copy() for key, value in base.items()} for name in METHODS}
    audit = {}
    for target, sources in enumerate(SOURCES):
        audit[CHANNEL_NAMES[target]] = {}
        cached = {}
        for method, (bands, filtered) in METHODS.items():
            by_horizon = [
                tuple((int(source), band) for source in sources for band in bands
                      if not filtered or mask[target, source, BANDS.index(band), block])
                for block in range(len(BLOCKS))
            ]
            method_audit = {
                block: {"pairs": [{"source": CHANNEL_NAMES[source], "band": band} for source, band in pairs],
                        "alpha": None, "val_mse": float(base["val"][:, target, idx].mean())}
                for idx, (block, pairs) in enumerate(zip(BLOCKS, by_horizon))
            }
            for pairs in dict.fromkeys(by_horizon):
                if not pairs:
                    continue
                blocks = [idx for idx, subset in enumerate(by_horizon) if subset == pairs]
                if pairs not in cached:
                    estimators, chosen, val_mse = fit_ridge(splits, target, pairs)
                    cached[pairs] = (fit_audit(chosen, val_mse), {
                        split: prediction_errors(splits[split], target, pairs, estimators, chosen)
                        for split in EVAL_SPLITS
                    })
                fit_summary, scores = cached[pairs]
                for split in EVAL_SPLITS:
                    errors[method][split][:, target, blocks] = scores[split][:, blocks]
                for block in blocks:
                    name = BLOCKS[block]
                    method_audit[name].update(alpha=fit_summary["alpha_by_block"][name],
                                              val_mse=fit_summary["val_mse_by_block"][name])
            audit[CHANNEL_NAMES[target]][method] = method_audit
        print(f"Final fits for {CHANNEL_NAMES[target]} complete", flush=True)
    return {method: {key: metrics(value) for key, value in by_split.items()}
            for method, by_split in {BASELINE: base, **errors}.items()}, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    reference = json.loads((PRIOR / "summary.json").read_text(encoding="utf-8"))
    previous_path = ROOT / "results/etth1_2c_step2_ridge_directml/summary.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    checkpoint = PRIOR / "1B-fixed.pth"
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=reference["seq_len"], label_len=0, pred_len=reference["pred_len"],
                             features="M", target="OT", freq="h", embed="timeF", enc_in=len(CHANNEL_NAMES),
                             task_name="long_term_forecast", seasonal_patterns="Monthly", batch_size=128,
                             num_workers=0, augmentation_ratio=0, is_training=0, band_method="gaussian_shared")
    model = Model(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).requires_grad_(False).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Bottleneck inference: {adapter} ({device}); Ridge: CPU", flush=True)
    splits = {name: extract(model, data_provider(config, name)[0], config.batch_size, device)
              for name in ("train", "val", "test")}
    windows = {name: len(split.residual) for name, split in splits.items()}
    if windows != reference["windows"] or windows != previous["windows"]:
        raise ValueError("The ETTh1 splits differ from the comparison runs.")
    with threadpool_limits(limits=2):
        fold_gains, fold_alphas, fold_id, folds = calculate_oof(splits["train"])
        empirical = fold_gains.mean(axis=0)
        valid_pairs = ~np.eye(len(CHANNEL_NAMES), dtype=bool)
        mask = (empirical > 0) & valid_pairs[:, :, None, None]
        labels_path = args.output / "delta_emp_bands.npz"
        np.savez_compressed(labels_path, delta_emp=empirical, fold_delta_emp=fold_gains,
                            valid_pairs=valid_pairs, selected_mask=mask, fold_id=fold_id,
                            fold_alphas=fold_alphas, target_names=CHANNEL_NAMES, source_names=CHANNEL_NAMES,
                            band_names=BANDS, block_names=BLOCKS)
        results, audit = score_final(splits, mask)
    for method in (BASELINE, "Ridge_both_all"):
        for split in EVAL_SPLITS:
            assert abs(results[method][split]["mse_1_96"] - previous["results"][method][split]["mse_1_96"]) < 1e-7
    passed = [method for method in METHODS
              if results[method]["val"]["mse_1_96"] <= VAL_TARGET
              and results[method]["test"]["mse_1_96"] < TEST_TARGET]
    causal = results[CAUSAL]
    base = results[BASELINE]
    causal_val_gain = base["val"]["mse_1_96"] - causal["val"]["mse_1_96"]
    causal_test_gain = base["test"]["mse_1_96"] - causal["test"]["mse_1_96"]
    reversal = causal_val_gain > 0 and causal_test_gain < 0
    report = {
        "checkpoint": str(checkpoint), "seq_len": config.seq_len, "pred_len": config.pred_len,
        "device": str(device), "backbone_backend": adapter, "ridge_backend": "CPU", "windows": windows,
        "folds": folds, "purge_gap": PURGE, "purge_definition": "96 window origins on each side of holdout",
        "labels": {"path": str(labels_path), "axes": ["target", "source", "band", "24h_block"],
                   "shape": list(empirical.shape), "space": "RevIN-normalized squared-error gain",
                   "aggregation": "unweighted mean of fold mean gains", "self_pair_value": 0,
                   "alpha_selection": "purged inner split within the outer training fold"},
        "source_filter": "strict positive empirical train OOF gain; no validation source filtering",
        "alpha_final": "minimum validation MSE after inverse RevIN per target and 24h block",
        "ridge_alpha_grid": list(RIDGE_ALPHAS), "results": results, "audit": audit,
        "previous": {name: previous["results"][name] for name in ("Ridge_low", "Ridge_both_causal")},
        "criteria": {"val_max": VAL_TARGET, "test_strictly_below": TEST_TARGET, "passing_methods": passed,
                     "causal_val_gain": causal_val_gain, "causal_test_gain": causal_test_gain,
                     "causal_val_test_reversal": reversal, "passes_round": bool(passed) and not reversal},
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table = format_results(results)
    (args.output / "metrics.txt").write_text(table + "\n", encoding="utf-8")
    print(table, flush=True)
    print(json.dumps(report["criteria"]), flush=True)


if __name__ == "__main__":
    main()

