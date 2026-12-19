"""Parameter/MAC report for the current KAEM RevIN; synthetic inference only.

From repo root: python utils/parameter.py
WSL with the configured Windows Python:
  bash scripts/run_hge_kan_directml.sh --runner utils/parameter.py

MACs count dense matrix products and quadrature weighted first moments. Scalar
elementwise operations, bias addition, nonlinearities and plain reductions are
excluded. Frozen layers still contribute inference MACs when executed.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.MultiScaleSpectralKAEM_MSE_RevIN import Model
from layers_KAEM.energy import SplineExpectation


class MatrixMACs(TorchDispatchMode):
    """Observe executed ATen products, including functional @ outside nn.Linear."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.by_module = defaultdict(int)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        op = str(func)
        if op in ('aten.mm.default', 'aten.bmm.default', 'aten.mv.default', 'aten.dot.default'):
            self.by_module[self.stack[-1] if self.stack else '<functional>'] += output.numel() * args[0].shape[-1]
        elif op in ('aten.addmm.default', 'aten.baddbmm.default', 'aten.addmv.default'):
            self.by_module[self.stack[-1] if self.stack else '<functional>'] += output.numel() * args[1].shape[-1]
        return output


def profile_model(model, batch_size=1):
    """Profile an eval forward on CPU without THOP, dataset loading or optimization."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if any(p.device.type != 'cpu' for p in model.parameters()):
        raise ValueError('Profile on CPU; the dense MAC count is device-independent')
    counter = MatrixMACs()
    handles = []
    moments = defaultdict(int)
    used = set()

    def enter(name):
        def hook(module, inputs):
            counter.stack.append(name or '<model>')
            used.update(id(p) for p in module.parameters(recurse=False))
        return hook

    def leave(module, inputs, output):
        counter.stack.pop()

    def moment_hook(name):
        def hook(module, inputs, output):
            # forward computes sum(weights * nodes) once for each coordinate.
            moments[name + '.weighted_first_moment'] += output.numel() * module.nodes.numel()
        return hook

    modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        for name, module in model.named_modules():
            handles.append(module.register_forward_pre_hook(enter(name)))
            handles.append(module.register_forward_hook(leave))
            if isinstance(module, SplineExpectation):
                handles.append(module.register_forward_hook(moment_hook(name)))
        with torch.no_grad(), counter:
            prediction = model(torch.zeros(batch_size, model.length, model.channels))
        expected = (batch_size, model.horizon, model.channels)
        if tuple(prediction.shape) != expected or not torch.isfinite(prediction).all():
            raise ValueError('Invalid model output')
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes.items():
            module.training = training

    parameters = list(model.named_parameters())
    total = sum(p.numel() for _, p in parameters)
    trainable = sum(p.numel() for _, p in parameters if p.requires_grad)
    unused = sum(p.numel() for _, p in parameters if id(p) not in used)
    matrix = dict(counter.by_module)
    if not matrix:
        raise RuntimeError('No matrix products observed; cannot report complete MACs')
    breakdown = {**matrix, **moments}
    return dict(parameters=total, trainable=trainable, frozen=total-trainable,
                unused_parameters=unused, matrix_macs=sum(matrix.values()),
                moment_macs=sum(moments.values()), macs=sum(breakdown.values()),
                breakdown=breakdown, input_shape=(batch_size,model.length,model.channels),
                output_shape=expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seq-len', type=int, default=96)
    parser.add_argument('--pred-len', type=int, default=96)
    parser.add_argument('--channels', type=int, default=7)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--freeze-baseline', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if min(args.seq_len,args.pred_len,args.channels,args.batch_size) < 1:
        parser.error('Dimensions and batch size must be positive')
    if args.seq_len % 16 or args.pred_len % 16:
        parser.error('seq-len and pred-len must be divisible by 16 (J=4)')
    torch.set_num_threads(2)
    model = Model(SimpleNamespace(seq_len=args.seq_len,pred_len=args.pred_len,enc_in=args.channels)).float()
    model.baseline.requires_grad_(not args.freeze_baseline)
    result = profile_model(model,args.batch_size)
    print('Model: MultiScaleSpectralKAEM_MSE_RevIN')
    print(f'Input: {result["input_shape"]} -> Output: {result["output_shape"]}')
    print(f'Freeze baseline: {args.freeze_baseline}')
    print(f'Total parameters:     {result["parameters"]:,}')
    print(f'Trainable parameters: {result["trainable"]:,}')
    print(f'Frozen parameters:    {result["frozen"]:,}')
    print(f'Unused mix parameters (included in total): {result["unused_parameters"]:,}')
    print('\nMAC breakdown per forward:')
    for name, count in result['breakdown'].items():
        print(f'  {name:<49} {count:>12,}')
    print(f'\nMatrix MACs:          {result["matrix_macs"]:,}')
    print(f'Weighted-moment MACs: {result["moment_macs"]:,}')
    print(f'Total MACs:           {result["macs"]:,} ({result["macs"]/1e6:.6f} M)')
    print(f'MACs per sample:      {result["macs"]//args.batch_size:,}')
    print('Convention: dense products + weighted first moment; excludes scalar elementwise,')
    print('bias, activation, exp, division and plain sums. No training or dataset access.')


if __name__ == '__main__':
    main()
