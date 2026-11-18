# Frozen v1 checkpoint: source selection and mixing diagnostics

CPU / ETTh1 / features=M / L=512 / T=96 / full validation and test: 2,785 windows each.
All parameters, buffers, and checkpoint bytes were verified unchanged. Choices were fixed using validation before the test pass.

Checkpoint SHA-256: `f02e70a6724bfd1b82390d7934d12c2aedfda2f17fe23da9fc8b82122a293675`

Gain here is **MSE off - MSE on**, not the shuffled-source label used to train the original KAN. Positive gain means the source helps.

| Mode | Test MSE | Test MAE | MSE improvement vs off |
|---|---:|---:|---:|
| No source | 0.375497252 | 0.398976713 | 0.00000% |
| Saved KAN source | 0.375527054 | 0.401301324 | -0.00794% |
| Validation measured gain: fixed | 0.375154793 | 0.401050150 | 0.09120% |
| Validation measured gain: per horizon | 0.374607861 | 0.400300562 | 0.23686% |

## One fixed source per destination

Try every one of six sources, average validation gain across windows and horizon, then choose the best. Use own history if maximum gain is nonpositive. All seven fixed choices had positive validation gain, so none used the fallback.

| Destination | Saved source | Measured source | Validation gain | Test gain |
|---|---|---|---:|---:|
| HUFL | OT | OT | 0.0047586 | 0.0005635 |
| HULL | LULL | LULL | 0.0015463 | -0.0006498 |
| MUFL | OT | OT | 0.0087042 | 0.0005149 |
| MULL | HULL | OT | 0.0014751 | 0.0021575 |
| LUFL | OT | OT | 0.0023652 | 0.0000165 |
| LULL | HULL | MULL | 0.0010634 | -0.0000405 |
| OT | LUFL | HULL | 0.0006187 | -0.0001650 |

## Mixing magnitude and horizon behavior

Across 42 directed pairs, abs(tanh(alpha)) ranges from 0.000299 to 0.159880. Mean absolute test forecast change ranges from 0.000087 to 0.066931 on the loader-standardized scale.
For OT -> MUFL, test change RMS is 0.083131 (7.53% of own forecast RMS), with a maximum absolute change of 0.546581. For OT -> LUFL, RMS is only 0.002499 (0.31%). Thus mixing affects some pairs clearly and others weakly.
31/42 pairs have both positive and negative gain over validation horizons. This triggers the per-horizon experiment: choose a fixed source or SELF for every destination/horizon using validation mean gain only. 17/672 destination/horizon choices fall back to SELF.
Of 1806 pair/horizon cells with positive validation gain, 1023 (56.64%) have negative test gain. For fixed measured choices, HULL, LULL and OT have positive validation gain but negative mean test gain.

## Interpretation

Measured validation selection improves test MSE over the saved KAN selection. Per-horizon selection improves MSE further. All source-enabled variants still have higher MAE than the no-source path.
This supports a limitation in the old selection criterion and in averaging source utility across horizons. It does not establish that mixing is globally ineffective: some output changes are material. Validation/test gain reversals indicate instability of source benefits across these splits, but do not prove temporal drift or statistical significance because windows overlap and no uncertainty analysis was performed.

![Gain by horizon](source_gain_horizons.png)

![Pair effects](pair_mixing_effects.png)

## Reproduce

```bash
conda activate cawkan2
python -m unittest discover -s tests -p test_source_diagnostics.py -v
python scripts/diagnose_source_selection.py
python scripts/render_source_diagnostics.py
```

Full 42-pair metrics: `pair_effects.csv`. Full 4,032 pair/horizon metrics: `horizon_effects.csv`. Selection and checkpoint audit: `report.json`.
