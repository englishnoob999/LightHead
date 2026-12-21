"""Additional norm objectives for the shared scale fitter."""
from lighthead.quantization.objectives.quant import Objective as LegacyObjective, fit_base, fit_residual

EXTRA={'norm25':2.5,'norm35':3.5,'norm4':4.,'norm5':5.}
class Objective(LegacyObjective):
    def __init__(self,gamma,g,name,sigma=None):
        super().__init__(gamma,g,'norm2' if name in EXTRA else name,sigma)
        if name in EXTRA:self.name=name;self.p=EXTRA[name]
