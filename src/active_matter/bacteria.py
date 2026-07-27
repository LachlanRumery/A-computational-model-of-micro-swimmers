from __future__ import annotations

from enum import Enum
from scipy.spatial import cKDTree  # type: ignore
import random
import numpy as np
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from fluid.fluid_config import FluidConditions

if TYPE_CHECKING:
    from boundaries.boundary import Boundary
    from src.simulation import SimulationConditions

import json
@dataclass
class BacteriaConfig:
    alpha: float = -1                                           # < 0 <=> pusher , 
                                                                # > 0 <=> puller
    length: float = 6                                           # length of the bacteria
    width: float = 1                                            # width of the bacteria
    circle_count: int = 20                                      # number of circles that make up the 
    initial_state: BacteriaState = BacteriaState.RUNNING        # if it is initially running or tumbling
    initial_position: np.ndarray = field(default_factory=lambda: np.zeros(2))  # initial position
    initial_orientation: np.ndarray = field(default_factory=lambda: np.zeros(2))  # initial orientaton
    initial_velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))  # initial velocity
                                                                # the bacteria will tumble rather than run
    D_r: float = 0.1                                            # rotational diffusion coefficient
    D_t: float = 0.1                                            # translational diffusion coefficient
    U_0: float = 1                                              # swim speed

    def __str__(self):
        return json.dumps(asdict(self), indent=4)

class Bacteria:
    def __init__(self, config: BacteriaConfig, simulations_conditions: SimulationConditions, 
                 fluid_conditions: FluidConditions) -> None:
        self.X = np.asarray(config.initial_position, dtype=float).copy()
        self.P = np.asarray(config.initial_orientation, dtype=float).copy()
        self.length = config.length
        self.width = config.width
        self.circles = self._create_circles(config.circle_count)
        self.state = config.initial_state
        self.D_r = config.D_r
        self.D_t = config.D_t
        self.dt =  simulations_conditions.dt
        self.w_i = lambda: random.gauss(0, 1)
        self.U_0 = config.U_0

    def _create_circles(self, N_circles: int) -> np.ndarray:
        """
        Returns:
            Array of shape (N_circles, 3):
            [x_position, y_position, radius]
        """

        a = self.length / 2
        b = self.width / 2

        # medial axis half-length
        c = np.sqrt(a**2 - b**2)

        # avoid zero radius at endpoints
        x = np.linspace(-c, c, N_circles + 2)[1:-1]

        # radius of each disk
        r = b * np.sqrt(1 - (x / c)**2)

        # local circle positions
        circles = np.column_stack((x, np.zeros_like(x), r))

        # orientation angle from P
        theta = np.arctan2(self.P[1], self.P[0])

        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        # rotate local positions
        circles[:, :2] = circles[:, :2] @ R.T

        # translate to absolute position
        circles[:, :2] += self.X

        return circles

    def closest_circle_pair(self, other: "Bacteria") -> tuple[int, int, float]:
        """
        Returns (i_self, i_other, gap): the indices into self.circles and
        other.circles of the closest circle pair, and the surface-to-surface
        gap between them (negative if overlapping).
        """
        A = self.circles
        B = other.circles

        if len(A) <= len(B):
            small, large = A, B
            small_is_self = True
        else:
            small, large = B, A
            small_is_self = False

        tree = cKDTree(small[:, :2])

        # Generous fixed search radius 
        search_radius = np.max(small[:, 2]) + np.max(large[:, 2]) + max(self.length, other.length)

        candidates = tree.query_ball_point(large[:, :2], r=search_radius)

        min_gap = np.inf
        best_large_idx = -1
        best_small_idx = -1

        for i, neighbours in enumerate(candidates):
            if not neighbours:
                continue

            large_xy = large[i, :2]
            large_r = large[i, 2]

            small_xy = small[neighbours, :2]
            small_r = small[neighbours, 2]

            delta = small_xy - large_xy
            dist = np.sqrt(np.sum(delta * delta, axis=1))
            surface_dist = dist - (small_r + large_r)

            j_local = np.argmin(surface_dist)
            if surface_dist[j_local] < min_gap:
                min_gap = surface_dist[j_local]
                best_large_idx = i
                best_small_idx = neighbours[j_local]

        if best_large_idx == -1 or best_small_idx == -1:
            # Fallback to an exact search over all circle pairs. The KD-tree
            # pass is normally enough, but this avoids hard failures in very
            # dense or nearly coincident configurations.
            for i, large_xy in enumerate(large[:, :2]):
                large_r = large[i, 2]

                delta = small[:, :2] - large_xy
                dist = np.sqrt(np.sum(delta * delta, axis=1))
                surface_dist = dist - (small[:, 2] + large_r)

                j_local = np.argmin(surface_dist)
                if surface_dist[j_local] < min_gap:
                    min_gap = surface_dist[j_local]
                    best_large_idx = i
                    best_small_idx = j_local

        if best_large_idx == -1 or best_small_idx == -1:
            raise RuntimeError(
                f"closest_circle_pair found no candidate pair between "
                f"{self} and {other} despite collides_with_bacteria=True"
            )

        if small_is_self:
            i_self, i_other = best_small_idx, best_large_idx
        else:
            i_self, i_other = best_large_idx, best_small_idx

        return i_self, i_other, min_gap

    def new_state(self) -> None:
        if random.random() < self.tumble_prop:
            self.state = BacteriaState.TUMBLING
        else:
            self.state = BacteriaState.RUNNING

    def brownian_translation(self) -> np.ndarray:
        return np.random.normal(0, 1, size=2) * np.sqrt(2 * self.D_t / self.dt)

    def brownian_rotation(self) -> np.ndarray:
        return np.random.normal(0, 1, size=2) * np.sqrt(2 * self.D_r / self.dt)
    
    def distance_to_bacteria(self, other: "Bacteria") -> float:
        """
        Returns the minimum distance between the surfaces of two bacteria.

        Negative values indicate overlap.
        """

        A = self.circles
        B = other.circles

        # Early exit using centre distance
        centre_dist = np.linalg.norm(self.X - other.X)

        if centre_dist > (self.length + other.length) / 2:
            return centre_dist - (self.length + other.length) / 2

        # Use smaller set for KD tree
        if len(A) < len(B):
            small = A
            large = B
        else:
            small = B
            large = A

        tree = cKDTree(small[:, :2])

        min_dist = np.inf

        # Search all possible overlapping/closest pairs
        search_radius = np.max(small[:, 2]) + np.max(large[:, 2]) + min_dist

        candidates = tree.query_ball_point(
            large[:, :2],
            r=search_radius
        )

        for i, neighbours in enumerate(candidates):

            if not neighbours:
                continue

            large_xy = large[i, :2]
            large_r = large[i, 2]

            small_xy = small[neighbours, :2]
            small_r = small[neighbours, 2]

            delta = small_xy - large_xy
            dist = np.sqrt(np.sum(delta * delta, axis=1))

            surface_dist = dist - (small_r + large_r)

            local_min = np.min(surface_dist)

            if local_min < min_dist:
                min_dist = local_min

        return min_dist

    def collides_with_bacteria(self, other: "Bacteria") -> bool:
        """
        Collision test using circle decomposition.

        self.circles:
            shape (N,3)
            columns: x, y, radius

        other.circles:
            shape (M,3)
        """

        A = self.circles
        B = other.circles

        # Early exit using bounding radii around centres
        max_ra = np.max(A[:, 2])
        max_rb = np.max(B[:, 2])

        centre_dist = np.linalg.norm(self.X - other.X)

        if centre_dist > (self.length + other.length) / 2 + max_ra + max_rb:
            return False


        # Build KD tree for smaller set
        if len(A) < len(B):
            small = A
            large = B
        else:
            small = B
            large = A

        tree = cKDTree(small[:, :2])

        # Largest possible search radius
        search_radius = np.max(small[:, 2]) + np.max(large[:, 2])

        # For every large circle find nearby small circles
        candidates = tree.query_ball_point(
            large[:, :2],
            r=search_radius
        )

        # Exact circle-circle check
        for i, neighbours in enumerate(candidates):

            if not neighbours:
                continue

            large_xy = large[i, :2]
            large_r = large[i, 2]

            small_xy = small[neighbours, :2]
            small_r = small[neighbours, 2]

            delta = small_xy - large_xy
            dist2 = np.sum(delta * delta, axis=1)

            radii = small_r + large_r

            if np.any(dist2 < radii * radii):
                return True

        return False

    def update_circles(self) -> None:
        """Recompute circle positions/orientation from the current X, P."""
        N_circles = len(self.circles)

        a = self.length / 2
        b = self.width / 2
        c = np.sqrt(a**2 - b**2)

        x = np.linspace(-c, c, N_circles + 2)[1:-1]
        r = b * np.sqrt(1 - (x / c)**2)

        circles = np.column_stack((x, np.zeros_like(x), r))

        theta = np.arctan2(self.P[1], self.P[0])
        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])
        circles[:, :2] = circles[:, :2] @ R.T
        circles[:, :2] += self.X

        self.circles = circles

    def get_nearby_boundaries(
        self,
        boundaries: list["Boundary"],
        buffer: float = 0.2
    ) -> list["Boundary"]:
        """
        Returns boundaries close enough to this swimmer that they
        should be collision checked.
        """

        nearby = []

        # Furthest point of swimmer from its centre
        swimmer_extent = np.max(
            np.linalg.norm(self.circles[:, :2] - self.X, axis=1)
            + self.circles[:, 2]
        )

        for boundary in boundaries:
            centre = np.asarray(boundary.centre) # type: ignore

            # Distance from swimmer centre to boundary centre
            distance = np.linalg.norm(self.X - centre)

            # Distance from swimmer centre to circular boundary
            distance_to_wall = abs(distance - boundary.radius) # type: ignore

            if distance_to_wall <= swimmer_extent + buffer:
                nearby.append(boundary)

        return nearby 