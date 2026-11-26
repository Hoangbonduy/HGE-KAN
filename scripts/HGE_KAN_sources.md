# Source modeling in HGE_KAN_2

## Stage 5: per-window KAN residuals

Stage 5 uses the same shared Own Linear as stage 0. A shared Conv1D encodes
each RevIN-normalized channel into 16 features. For each ordered off-diagonal
pair, a shared SiLU and cubic B-spline KAN (32 -> 16 -> 8, three grid
intervals) feeds a residual head with `pred_len` outputs and a gain head with
two outputs. The gain groups are the near and far halves, with the middle
step of an odd horizon in the near half.

The three equally weighted losses are Own MSE, MSE for all Own-plus-residual
candidates, and gain MSE. Forecast errors use the destination's inverse RevIN.
Within each candidate's group, the gain target is Own MSE minus candidate MSE.
The gain target and gain head's input features are detached. At inference each
window and destination selects the highest-scoring source in each group when
its gain is strictly positive, and otherwise uses Own. A single-channel input
uses Own throughout. Stage 5 checkpoints use their own model ID suffix.

Run the two ETTh1 configurations from the repository root using the same
environment and seed:

```bash
MODEL_NAME=HGE_KAN_2 GPU_BACKEND=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash scripts/Etth1/etth1_96_baseline.sh
MODEL_NAME=HGE_KAN_2 GPU_BACKEND=cpu SOURCE_STAGE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash scripts/Etth1/etth1_96_baseline.sh
```

Compare the final test MSE after each run restores its best validation checkpoint.

From WSL, the script defaults to DirectML and looks for the Windows
`.hge-directml-python` environment in the Codex workspaces. Set `DML_PYTHON`
to an explicit WSL path if the environment is elsewhere or several matches
exist. If needed, install the runner dependencies in the chosen Windows
Python while keeping its DirectML-compatible PyTorch version:

```bash
export DML_PYTHON=/mnt/c/path/to/your/directml/python.exe
"$DML_PYTHON" -m pip install 'numpy<2' pandas matplotlib scikit-learn scipy sktime huggingface-hub patool tqdm
MODEL_NAME=HGE_KAN_2 bash scripts/Etth1/etth1_96_baseline.sh
```

## Stages 0–4: source mixing and gain KAN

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
MODEL_NAME=HGE_KAN_2 GPU_BACKEND=cpu SOURCE_STAGE=4 bash scripts/Etth1/etth1_96_baseline.sh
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
