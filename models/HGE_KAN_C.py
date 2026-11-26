"""First-day correction with a cubic spline on each input edge."""

from layers.SplineLinear import SplineLinear
from models.HGE_KAN_B import Model as LinearCorrection


class Model(LinearCorrection):
    input_projection = SplineLinear
