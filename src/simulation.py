from __future__ import annotations

from pathlib import Path

from lubrication_force import calculate_lubrication_force, report_lubrication
import numpy as np
from profiler.profiler import Profiler
from scipy.spatial import cKDTree  # type: ignore
from dataclasses import dataclass
from datetime import datetime
import h5py
from typing import TYPE_CHECKING

profiler = Profiler()

if TYPE_CHECKING:
    from src.active_matter.bacteria import Bacteria
from src.boundaries.boundary import Boundary
from src.fluid.fluid import Fluid

@dataclass
class SimulationConditions:
    dt: float
    t: float 
    lubrication_force_active: bool = True
    lubrication_epsilon_max: float = 0.5
    stiffness_constant: float = 0.3
    lubrication_force_constant: float = 500
    lubrication_torque_constant: float = 0.1

@dataclass
class SimulationOutput:
    path: str = "./results"
    name: str = ""
    save_intervals: int = 1

class Simulation: 
    def __init__(self, SimulationConditions: SimulationConditions, SimulationOutput: SimulationOutput, swimmers, 
                 fluid: Fluid, boundaries: list[Boundary]) -> None:
        self.dt = SimulationConditions.dt
        self.t = SimulationConditions.t
        self.lubrication_force_active = SimulationConditions.lubrication_force_active
        self.lubrication_epsilon_max = SimulationConditions.lubrication_epsilon_max
        self.save_intervals = SimulationOutput.save_intervals
        self.stiffness_constant = SimulationConditions.stiffness_constant
        self.lubrication_force_constant = SimulationConditions.lubrication_force_constant
        self.lubrication_torque_constant = SimulationConditions.lubrication_torque_constant

        self.swimmers: list[Bacteria] = swimmers
        self.fluid = fluid

        self.boundaries = boundaries

        # Saving results

        N = len(swimmers)
        nx, ny = fluid.nx, fluid.ny

        self.out_path = Path(SimulationOutput.path)

        now = datetime.now()
        run_id = str(now)  # remove "0x"

        if SimulationOutput.name != "":
            run_id = SimulationOutput.name

        self.run_path = self.out_path / run_id
        self.run_path.mkdir(parents=True, exist_ok=True)

        self.file_path = self.run_path / "simulation.h5"
        self.file = h5py.File(self.file_path, "w")

        """
        Uncomment the compression and shuffle to reduce file size, however, will massively increase
        computation time.
        """

        self.position = self.file.create_dataset(
            "swimmers/position",
            shape=(0, N, 2),
            maxshape=(None, N, 2),
            dtype="float32",
#           compression="lzf", 
#           shuffle=True,
        )

        self.orientation = self.file.create_dataset(
            "swimmers/orientation",
            shape=(0, N, 2),
            maxshape=(None, N, 2),
            dtype="float32",
#           compression="lzf",
#           shuffle=True,
        )

        # Fluid datasets
        self.velocity_x = self.file.create_dataset(
            "fluid/velocity_x",
            shape=(0, nx, ny),
            maxshape=(None, nx, ny),
            dtype="float32",
            #compression="lzf",
            #shuffle=True,
        )

        self.velocity_y = self.file.create_dataset(
            "fluid/velocity_y",
            shape=(0, nx, ny),
            maxshape=(None, nx, ny),
            dtype="float32",
#           compression="lzf",
#           shuffle=True,
        )

        self.time = self.file.create_dataset(
            "time", shape=(0,), maxshape=(None,), dtype="float32",
#            compression="lzf",
#            shuffle=True,
        )
   
    def run_simulation(self) -> None:
        n_steps = int(self.t / self.dt)
        print_every = 1

        for i in range(n_steps):
            if i % self.save_intervals == 0:
                self._save_frame(i * self.dt)
            if i % print_every == 0:
                print(f"Progress: {(i / n_steps) * 100}%")
            self.step()
        
        self._save_frame(n_steps * self.dt)
        profiler.report()
        self.fluid.report()
        report_lubrication()
        for i in self.boundaries:
            i.report()
        print("Done!")
        self.file.close()

    @profiler.track
    def _save_frame(self, t: float) -> None:
        """Append the current swimmer and fluid state as a new frame in
        each HDF5 dataset, growing the time axis by one each call."""

        positions = np.array([s.X for s in self.swimmers], dtype="float32")
        orientations = np.array([s.P for s in self.swimmers], dtype="float32")

        # Fluid may not have been solved yet on the very first call
        # (e.g. if save happens before step() ever runs) -- guard rather
        # than writing None into the dataset.
        if self.fluid.ux is None or self.fluid.uy is None:
            velocity_x = np.zeros((self.fluid.nx, self.fluid.ny), dtype="float32")
            velocity_y = np.zeros((self.fluid.nx, self.fluid.ny), dtype="float32")
        else:
            # self.fluid.ux/uy are (ny, nx); datasets are declared (nx, ny),
            # so transpose to match the declared dataset shape.
            velocity_x = self.fluid.ux.T.astype("float32")
            velocity_y = self.fluid.uy.T.astype("float32")

        self._append(self.position, positions)
        self._append(self.orientation, orientations)
        self._append(self.velocity_x, velocity_x)
        self._append(self.velocity_y, velocity_y)
        self._append(self.time, np.array([t], dtype="float32"))

    @staticmethod
    def _append(dataset: h5py.Dataset, frame: np.ndarray) -> None:
        """Grow an HDF5 dataset's time axis (axis 0) by one and write
        `frame` into the newly created slot."""
        n = dataset.shape[0]
        dataset.resize(n + 1, axis=0)
        dataset[n] = frame

    def _perp_2d(self, P: np.ndarray) -> np.ndarray:
        """90-degree counterclockwise rotation of a 2D vector -- represents
        z_hat x P for an in-plane vector P, since 2D torque is a scalar
        (the z-component of a 3D torque vector)."""
        return np.array([-P[1], P[0]])

    @profiler.track
    def step(self) -> None:
        positions = np.array([s.X for s in self.swimmers])
        self.fluid.solve_velocity_field(self.swimmers)
        tree = cKDTree(positions)

        n = len(self.swimmers)
        lub_forces = [np.zeros(2) for _ in range(n)]
        lub_torques = [0.0 for _ in range(n)]
        col_forces = [np.zeros(2) for _ in range(n)]
        col_torques = [0.0 for _ in range(n)]

        for idx, swimmer in enumerate(self.swimmers):
            nearby = tree.query_ball_point(
                swimmer.X, r=max(1.2 * swimmer.length, 1.2 * swimmer.width)
            )
            for j in nearby:
                if j <= idx:
                    continue  # visit each unordered pair exactly once
                other = self.swimmers[j]

                _, _, gap = swimmer.closest_circle_pair(other)
                if self.lubrication_force_active and gap / swimmer.length < self.lubrication_epsilon_max:
                    lub_force, tau = calculate_lubrication_force(
                        swimmer=swimmer, other=other, mu=self.fluid.mu, lubrication_torque_constant=self.lubrication_torque_constant,
                        lubrication_force_constant = self.lubrication_force_constant
                    )
                    other_force, other_tau = calculate_lubrication_force(
                        swimmer=other, other=swimmer, mu=self.fluid.mu, lubrication_torque_constant=self.lubrication_torque_constant,
                        lubrication_force_constant = self.lubrication_force_constant
                    )

                    lub_forces[idx] += lub_force
                    lub_torques[idx] += tau
                    lub_forces[j] += other_force
                    lub_torques[j] += other_tau

                if swimmer.collides_with_bacteria(other):
                    F_on_i, F_on_j, tau_i, tau_j = self.resolve_collision(swimmer, other)
                    col_forces[idx] += F_on_i 
                    col_torques[idx] += self.lubrication_torque_constant * tau_i
                    col_forces[j] += F_on_j 
                    col_torques[j] += self.lubrication_torque_constant * tau_j

        # boundaries can stay per-swimmer since they're not pairwise
        for idx, swimmer in enumerate(self.swimmers):
            nearby_boundaries = swimmer.get_nearby_boundaries(boundaries=self.boundaries)
            for boundary in nearby_boundaries:
                if boundary.is_colliding(swimmer):
                    b_force, b_torque = boundary.effect_on_swimmer(swimmer)
                    col_forces[idx] += b_force
                    col_torques[idx] += b_torque

        # second pass: integrate, now that all forces are known simultaneously
        for idx, swimmer in enumerate(self.swimmers):
            force = col_forces[idx] + lub_forces[idx]
            torque = col_torques[idx] + lub_torques[idx] 

            U = self.fluid.get_fluid_velocity_for_swimmer(swimmer)
            del_U = self.fluid.get_del_fluid_velocity_for_swimmer(swimmer)
            X_dot = (
                U
                + swimmer.U_0 * swimmer.P
                + 0.5 * (np.eye(2) + np.outer(swimmer.P, swimmer.P)) @ force
                + swimmer.brownian_translation()
            )
            swimmer.X += self.dt * X_dot

            P_dot = (
                (np.eye(2) - np.outer(swimmer.P, swimmer.P)) @ del_U @ swimmer.P
                + 6 * torque * self._perp_2d(swimmer.P)
                + swimmer.brownian_rotation()
            )
            swimmer.P += self.dt * P_dot
            swimmer.P /= np.linalg.norm(swimmer.P)
            swimmer.update_circles()
       
        for swimmer in self.swimmers:
            nearby_boundaries = swimmer.get_nearby_boundaries(boundaries=self.boundaries)
            for boundary in nearby_boundaries:
                if boundary.is_colliding(swimmer):
                    boundary.enforce_boundary(swimmer)

    @profiler.track
    def enforce_pairwise_collision(self, swimmer: "Bacteria", other: "Bacteria") -> None:
        i, j, gap = swimmer.closest_circle_pair(other)

        if gap >= 0:
            return

        p_i = swimmer.circles[i][0:2]
        p_j = other.circles[j][0:2]

        separation = p_j - p_i
        dist = np.linalg.norm(separation)

        if dist < 1e-12:
            normal = np.array([1.0, 0.0])
        else:
            normal = separation / dist

        push = 0.5 * (-gap) * normal
        if np.linalg.norm(push) > 1.0:   # tune vs your swimmer size
            print(f"BIG PUSH: gap={gap}, push={push}, |push|={np.linalg.norm(push):.2f}")

        swimmer.X -= push
        other.X += push

        swimmer.update_circles()
        other.update_circles()

    @profiler.track
    def resolve_collision(self, swimmer, other):
        k = self.stiffness_constant
        i, j, gap = swimmer.closest_circle_pair(other)  # points on swimmer, other
        p_i = swimmer.circles[i][0:2]
        p_j = other.circles[j][0:2]
        normal = (p_j - p_i)
        dist = np.linalg.norm(normal)
        normal /= dist
        overlap = -gap  # positive when penetrating
        if overlap <= 0:
            return np.zeros(2), np.zeros(2), 0.0, 0.0

        F_mag = k * (overlap) ** 2 
        if F_mag > 1e6:  # or whatever threshold is clearly unreasonable for your units
            print(f"HUGE force: overlap={overlap}, F_mag={F_mag}, k={k}")
        F_on_i = -F_mag * normal   # pushes swimmer away from other
        F_on_j =  F_mag * normal   # equal & opposite

        r_i = p_i - swimmer.X
        r_j = p_j - other.X
        tau_i = 0.1 * r_i[0]*F_on_i[1] - r_i[1]*F_on_i[0]
        tau_j = 0.1 * r_j[0]*F_on_j[1] - r_j[1]*F_on_j[0]

        return F_on_i, F_on_j, tau_i, tau_j