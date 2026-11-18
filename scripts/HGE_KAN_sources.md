# Source mixing and gain KAN (HGE_KAN_2)

Stages are enabled by `--source_stage`: 0 = original RevIN + Linear baseline;
1/2 = source mixing and detached counterfactual gain labels; 3 = shared gain KAN;
4 = validation source selection and final mixed forecast.

For destination i and source j != i, use the separately affine-RevIN-normalized
histories: u_ij = x_i + tanh(alpha_ij) * x_j. There are C*(C-1) zero-initialized
scalars (42 for ETTh1). The same Linear(seq_len,pred_len) predicts every pair.
All pair outputs are inverted using destination i's affine parameters, mean and
standard deviation. Statistics are recomputed per input window.

Training samples one source per destination/sample. Its counterfactual uses the
same destination and weight, with source j taken from a random nonzero cyclic
permutation of the minibatch. Labels are detached squared-error differences,
per forecast time, shape [B,C,pred_len] for one sampled source: delta = (shuffled - truth)^2 - (real - truth)^2.
A singleton final minibatch trains own/source MSE; gain regression is masked
because it has no other sample to shuffle.

One shared Chebyshev KAN has dimensions (2*seq_len+2)->8->8. Its inputs are the
two normalized histories, tanh(alpha_ij), and destination RevIN standard deviation.
Each KAN edge is a learned degree-3 Chebyshev polynomial on tanh(input).
Eight output coefficients define gain(t)=sum_{k=0}^7 c_k*T_k(t), t in [-1,1].
The horizon basis is rebuilt from pred_len (96 or 336, etc). Full source scores
have shape [B,C,C-1,pred_len]. The joint objective is the unweighted sum of own
forecast MSE, genuine-source forecast MSE, and detached-target gain MSE.

After each epoch, only histories from the validation loader are scored. Scores
are averaged across samples and horizon. One highest-scoring source (excluding
self) is fixed per destination, even if all predicted gains are negative. Final
inference mixes that selected source and runs the shared Linear, then destination
RevIN inverse. Selected source slots are persistent checkpoint buffers. Validation
future labels are used for validation MSE/early stopping, never source selection.
No warm-up phase is added.

Run from this repo root in conda `cawkan2`:

```bash
python -m unittest discover -s tests -v
python scripts/smoke_hge_sources.py
python scripts/check_linear_10s.py
bash scripts/Etth1/etth1_96_baseline.sh  # baseline, stage 0
bash scripts/Etth1/etth1_96_linear.sh    # full source model, stage 4
```

The short diagnostic reports own forecast, predicted-source forecast, and an
oracle that picks one fixed source per destination from the mean true validation
gain. Oracle labels are used exclusively for that report. Gain is relative to a
shuffled source, so its oracle need not minimize absolute MSE. A 20-batch smoke
run establishes finite behavior, not comparative forecast quality.

Tests cover zero-mixer equivalence, destination RevIN, directed parameter count,
real-data Linear/mixer updates, gain signs and detach, source-only permutations,
96/336 horizons, fitting synthetic gain curves, finite joint-loss gradients,
validation-history-only selection, selected forecast correctness and checkpoint
round trips. Steps 1/2 are tested before the KAN fitting/integration gates.
