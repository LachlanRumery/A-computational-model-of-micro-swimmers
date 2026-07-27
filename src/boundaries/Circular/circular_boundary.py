from __future__ import annotations

import numpy as np

from dataclasses import dataclass
from scipy.spatial import cKDTree # type: ignore
from boundaries.boundary import Boundary, BoundaryConfig
from fluid.fluid import Fluid
from profiler.profiler import Profiler
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from active_matter.bacteria import Bacteria

profiler = Profiler()

@dataclass
class CircularBoundaryConfig(BoundaryConfig):
    radius: float
    centre: tuple[float, float]
    k_collision: float

class CircularBoundary(Boundary):
    def __init__(self, config: CircularBoundaryConfig):
        super().__init__(config)

        self.radius = config.radius
        self.centre = config.centre

        self.__n_check_points: int = 50
        self.__check_points = np.zeros((self.__n_check_points, 2))

        theta = np.linspace(0, 2*np.pi, self.__n_check_points, endpoint=False)

        self.__check_points[:, 0] = self.radius * np.cos(theta)
        self.__check_points[:, 1] = self.radius * np.sin(theta)

        self.__cKDTree = cKDTree(self.__check_points)
        self.k_collision = config.k_collision

    def get_cKDTree(self) -> tuple[cKDTree, float]:
        return (self.__cKDTree, (2 * np.pi * self.radius) / self.__n_check_points)

    def effect_on_fluid(self, fluid: Fluid, swimmers):
        return super().effect_on_fluid(fluid, swimmers)

    @profiler.track
    def is_colliding(self, swimmer: Bacteria) -> bool:
        circles = swimmer.circles

        delta = np.linalg.norm(
            swimmer.X - np.asanyarray(self.centre)
        )

        inside = delta < self.radius

        distances = np.linalg.norm(
            circles[:, :2] - np.asarray(self.centre),
            axis=1
        )

        radii = circles[:, 2]


        if inside:
            return bool(np.any(distances + radii > self.radius))
        else:
            return bool(np.any(distances - radii < self.radius))
     
    
    @profiler.track
    def enforce_boundary(self, swimmer: Bacteria):
        """
        This should only be called if there is a detected collision between the boundary
        and a swimmer - it will not validate that there is a collision as this is an expensive process.
        """
        centre = np.asarray(self.centre)
        circles = swimmer.circles
        circle_positions = circles[:, :2]
        circle_radii = circles[:, 2]

        vectors = circle_positions - centre
        distances = np.linalg.norm(vectors, axis=1)
        normals = vectors / distances[:, None]

        swimmer_distance = np.linalg.norm(swimmer.X - centre)
        inside = swimmer_distance < self.radius

        if inside:
            penetration = distances + circle_radii - self.radius
            contact_normals = -normals
        else:
            penetration = self.radius - (distances - circle_radii)
            contact_normals = normals

        contacts = penetration > 0
        if not np.any(contacts):
            return

        worst = np.argmax(penetration[contacts])
        correction = contact_normals[contacts][worst] * penetration[contacts][worst]

        swimmer.X += correction
        swimmer.update_circles()

    @profiler.track
    def effect_on_swimmer(self, swimmer) -> tuple[np.ndarray, float]:
        """
        Calculate force and torque on a swimmer due to a boundary collison.

        @requires swimmer is colliding with the wall.
        """
        circles = swimmer.circles

        centre = np.asarray(self.centre)

        circle_positions = circles[:, :2]
        circle_radii = circles[:, 2]

        # Vector from boundary centre to circle centres
        vectors = circle_positions - centre
        distances = np.linalg.norm(vectors, axis=1)

        # Avoid divide-by-zero
        normals = vectors / distances[:, None]

        # Determine whether swimmer is inside or outside the boundary
        swimmer_distance = np.linalg.norm(swimmer.X - centre)
        inside = swimmer_distance < self.radius


        if inside:
            # Circle extends beyond the wall
            penetration = distances + circle_radii - self.radius
            contact_normals = -normals
        else:
            # Circle penetrates into the domain
            penetration = self.radius - (distances - circle_radii)
            contact_normals = normals

        contacts = penetration > 0

        if not np.any(contacts):
            return np.zeros(2), 0.0

        force = np.zeros(2)
        torque = 0.0

        for pos, delta, normal in zip(
            circle_positions[contacts],
            penetration[contacts],
            contact_normals[contacts]
        ):
            # Spring penalty force
            F = self.k_collision * delta**2 * normal

            force += F

            # Lever arm from swimmer centre
            r = pos - swimmer.X

            # 2D cross product
            torque += r[0] * F[1] - r[1] * F[0]

        return force, torque
    
    def report(self):
        profiler.report()