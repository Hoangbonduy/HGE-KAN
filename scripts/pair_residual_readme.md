# Frozen Own + OT residual Linear

`scripts/Etth1/etth1_96_linear.sh` now fits only two independent
`Linear(512, 96, bias=True)` heads: OT -> MUFL and OT -> HUFL.
`checkpoints/v1/checkpoint.pth` provides frozen Own, RevIN, and current mixer
weights. Each correction reads OT's normalized history and is added to the
destination Own prediction before the destination RevIN inverse.

The heads start at zero. Adam uses lr=0.001, batch size 32, seed 2021,
at most 100 epochs, and patience 10. Each pair selects its own lowest
validation-MSE epoch among fitted epochs. The zero-correction baseline
(epoch 0) is recorded separately so a worse fitted model is visible.
Train/validation/test use the original ETTh1 preprocessing and splits.
No test score is used to select a head.

GPU is required. CUDA is preferred; DirectML supports Intel/AMD GPUs.
The script raises an error if no GPU is available, a software rendering
adapter is selected, or DirectML warns that an operator would fall back
to CPU. CPU data loading, preprocessing, and metric bookkeeping are used;
all model forward passes and residual forward/backward passes run on GPU.

CUDA or WSL DirectML:

```bash
PYTHON=/path/to/gpu/python bash scripts/Etth1/etth1_96_linear.sh
```

Native Windows DirectML invoked from WSL:

```bash
PYTHON=/mnt/c/path/to/directml/python.exe \
DATA_PYTHON=/path/to/original/linux/python \
GPU_BACKEND=directml bash scripts/Etth1/etth1_96_linear.sh
```

`DATA_PYTHON` exports the original dataset's exact arrays to
`logs/v1_pair_residual_linear/prepared_data.npz`. Native Windows runs the
model and training using those arrays. The existing Linux environment
does not need to be modified.

Outputs under `logs/v1_pair_residual_linear/`:

- `run.log`: device, baseline metrics, and training epochs.
- `training_history.csv`: per-pair train and validation curves.
- `residual_heads.pth`: the two selected heads and base checkpoint hash.
- `comparison.csv` and `summary.md`: completed validation/test tables.
- `report.json`: full configuration, device, metrics, and frozen-state audit.

The original checkpoint is never overwritten. At completion the script
checks its SHA-256 and every Own parameter/buffer against their initial
values and asserts no Own gradients were computed.
