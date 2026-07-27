from __future__ import annotations

import numpy as np

from dataclasses import asdict, dataclass
from abc import ABC, abstractmethod
from scipy.spatial import cKDTree # type: ignore
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluid.fluid import Fluid

@dataclass
class BoundaryConfig:
    def __str__(self):
        return json.dumps(asdict(self), indent=4)

class Boundary(ABC):
    @abstractmethod
    def __init__(self, config) -> None:
        super().__init__()

    @abstractmethod
    def get_cKDTree(self) -> tuple[cKDTree, float]:
        """
        Returns a cKDTree that contains points along the boundary such that each bacteria does not have to check 
        if it is colliding. 

        The int returned is the additive cutoff distance. This will be dependant on the implementation of the points.
        """
        pass

    @abstractmethod
    def effect_on_fluid(self, fluid: Fluid, swimmers):
        """Modify fluid field due to boundary."""
        pass

    @abstractmethod
    def is_colliding(self, swimmer) -> bool:
        """Returns if the provided swimmer is colliding with the wall"""
        pass

    @abstractmethod
    def enforce_boundary(self, swimmer):
        pass

    @abstractmethod
    def effect_on_swimmer(self, swimmer) -> tuple[np.ndarray, float]:
        """
        Returns a force and a torque that should be applied to the swimmer.    
        """
    
    @abstractmethod
    def report(self):
        pass
