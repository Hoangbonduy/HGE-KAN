"""Per-channel residual Ridge. Inputs/outputs use Train StandardScaler units.

X: [N, C, L], R: [N, C, H], B: [C, L, H]. No intercept.
Centered histories already equal affine-free RevIN Z * history scale;
apply() adds the correction directly, without another scale multiplication.
"""
import numpy as np


def features(history):
    """Center on the history axis, preserving input precision before float64."""
    if hasattr(history, 'detach'):
        centered = history - history.mean(dim=-1, keepdim=True)
        return centered.detach().cpu().numpy().astype(np.float64)
    return np.asarray(history - history.mean(axis=-1, keepdims=True), dtype=np.float64)


def fit(train_x, train_residual, val_x, val_residual, alphas):
    x, residual, vx, vr = [np.asarray(a, dtype=np.float64) for a in
                          (train_x, train_residual, val_x, val_residual)]
    if x.ndim != 3 or residual.shape[:2] != x.shape[:2]:
        raise ValueError('Expected [N, C, L] features and [N, C, H] residuals')
    weights = np.zeros((x.shape[1], x.shape[2], residual.shape[2]), np.float64)
    selected = []
    for c in range(x.shape[1]):
        gram, rhs = x[:, c].T @ x[:, c], x[:, c].T @ residual[:, c]
        eig, vec = np.linalg.eigh(gram)
        projected = vec.T @ rhs
        best, chosen = float(np.square(vr[:, c]).mean()), None
        for alpha in alphas:
            if not np.isfinite(alpha) or alpha <= 0:
                raise ValueError('alpha must be positive and finite')
            beta = vec @ (projected / (np.maximum(eig, 0)[:, None] + alpha))
            loss = float(np.square(vr[:, c] - vx[:, c] @ beta).mean())
            if loss < best:
                best, chosen, weights[c] = loss, float(alpha), beta
        selected.append(chosen)
    return weights, selected


def apply(base, centered_history, weights):
    """All arrays use [N, C, H/L]; no RevIN scale is applied here."""
    return base + np.einsum('nci,cij->ncj', centered_history, weights)


def save(path, weights, channels):
    np.savez_compressed(path, weights=np.asarray(weights, dtype=np.float64),
                        channels=np.asarray(channels), fit_intercept=np.array(False))


def load(path, channels):
    with np.load(path, allow_pickle=False) as saved:
        if list(saved['channels']) != list(channels):
            raise ValueError('Residual Ridge channel order mismatch')
        if bool(saved['fit_intercept']):
            raise ValueError('Residual Ridge must have no intercept')
        return saved['weights'].copy()


# Optional train-integrated D0 layer. Buffers are saved together with the EBM.
import torch
from torch import nn


class ChannelResidualRidge(nn.Module):
    """History-centered, no-intercept correction in Train StandardScaler units.

    fit_full_train accepts Train-only sufficient statistics. In the 2A pilot B
    is fixed during each epoch; this is alternating optimization, not an exact
    per-minibatch variable-projection gradient.
    """
    def __init__(self, channels, lookback, horizon, alpha, mask):
        super().__init__()
        alpha=torch.as_tensor(alpha,dtype=torch.float64)
        mask=torch.as_tensor(mask,dtype=torch.float64)
        if alpha.shape!=(channels,) or mask.shape!=(channels,):
            raise ValueError('alpha and mask must have one entry per channel')
        if not torch.all(torch.isfinite(alpha)&(alpha>0)):
            raise ValueError('finite positive Ridge alpha required')
        if not torch.all((mask==0)|(mask==1)):
            raise ValueError('D0 requires a fixed binary mask')
        self.register_buffer('B',torch.zeros(channels,lookback,horizon,dtype=torch.float64))
        self.register_buffer('alpha',alpha.clone())
        self.register_buffer('mask',mask.clone())

    @staticmethod
    def centered(x):
        history=x.transpose(1,2)
        return history-history.mean(-1,keepdim=True)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(self.B.shape[1],self.B.shape[0]):
            raise ValueError('D0 expects its fixed [batch,lookback,channels] order')
        centered=self.centered(x)
        correction=torch.einsum('ncl,clh->nch',centered,self.B.to(x))
        return (correction*self.mask.to(x)[None,:,None]).transpose(1,2)

    @torch.no_grad()
    def fit_full_train(self,gram,rhs):
        if self.B.device.type!='cpu' or self.B.dtype!=torch.float64:
            raise ValueError('Full-Train Ridge solver requires CPU float64')
        gram=torch.as_tensor(gram,dtype=torch.float64,device='cpu')
        rhs=torch.as_tensor(rhs,dtype=torch.float64,device='cpu')
        eye=torch.eye(self.B.shape[1],dtype=torch.float64)
        beta=torch.linalg.solve(gram+self.alpha[:,None,None]*eye,rhs)
        beta*=self.mask[:,None,None]
        if not torch.isfinite(beta).all():raise FloatingPointError('Nonfinite Ridge solution')
        self.B.copy_(beta)
        return self.B

    def penalty(self):
        return (self.alpha[:,None,None]*self.B.square()*self.mask[:,None,None]).sum()
