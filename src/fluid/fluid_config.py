from dataclasses import asdict, dataclass
import json

@dataclass
class FluidConditions:
    viscosity: float # fluid visocistiy
    nx: int
    ny: int
    Lx: int
    Ly: int
    sigma: float

    def __str__(self) -> str:
        return json.dumps(asdict(self), indent=4)
