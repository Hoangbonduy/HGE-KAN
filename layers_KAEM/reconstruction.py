from torch import nn

class Reconstruction(nn.Module):
    def forward(self, coefficients, wavelet, stats, normalization=None):
        series = wavelet.inverse(coefficients)
        if normalization is not None:
            return normalization.inverse(series, stats)
        return series * stats.scale + stats.mean
