"""Device and Adam support for the DirectML PyTorch backend."""

import warnings

import torch


def acquire_directml_device(index):
    try:
        import torch_directml
    except ImportError as exc:
        raise RuntimeError('Install torch-directml in the Python environment running HGE-KAN.') from exc
    if not torch_directml.is_available() or not 0 <= index < torch_directml.device_count():
        raise RuntimeError(f'DirectML GPU {index} is unavailable.')
    adapter = torch_directml.device_name(index).rstrip(chr(0))
    if any(word in adapter.lower() for word in ('basic render', 'software', 'warp')):
        raise RuntimeError(f'DirectML selected a software adapter: {adapter}')
    return torch_directml.device(index), adapter


def show_fallback_warnings():
    warnings.filterwarnings('default', message=r'.*(fall back|fallback).*CPU.*')


class PrimitiveAdam(torch.optim.Optimizer):
    """Apply the Adam equations without the lerp operator."""

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state.update(step=0, m=torch.zeros_like(parameter), v=torch.zeros_like(parameter))
                state['step'] += 1
                grad = parameter.grad
                state['m'].mul_(beta1).add_(grad, alpha=1 - beta1)
                state['v'].mul_(beta2).add_(grad.square(), alpha=1 - beta2)
                denominator = state['v'].sqrt() / (1 - beta2 ** state['step']) ** 0.5 + group['eps']
                rate = group['lr'] / (1 - beta1 ** state['step'])
                parameter.add_(state['m'] / denominator * -rate)
