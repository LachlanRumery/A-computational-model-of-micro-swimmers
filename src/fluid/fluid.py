from __future__ import annotations
import numpy as np
from typing import TYPE_CHECKING, Sequence

from profiler.profiler import Profiler
from src.fluid.fluid_config import FluidConditions
from scipy.ndimage import map_coordinates
if TYPE_CHECKING:
    from src.active_matter.bacteria import Bacteria

profiler = Profiler()

class Fluid:
    """Periodic-domain Stokes flow solver (Fourier/spectral method)
    for point-force (stresslet) swimmers."""

    def __init__(self, fluid_config: FluidConditions):
        self.nx, self.ny = fluid_config.nx, fluid_config.ny
        self.Lx, self.Ly = fluid_config.Lx, fluid_config.Ly
        self.mu = fluid_config.viscosity
        self.sigma = fluid_config.sigma

        # Grid
        self.x = np.linspace(-fluid_config.Lx/2, fluid_config.Lx/2, fluid_config.nx)
        self.y = np.linspace(-fluid_config.Ly/2, fluid_config.Ly/2, fluid_config.ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)

        self.dx = self.x[1] - self.x[0]
        self.dy = self.y[1] - self.y[0]

        # Fourier wavenumbers
        kx = 2*np.pi*np.fft.fftfreq(fluid_config.nx, self.dx)
        ky = 2*np.pi*np.fft.fftfreq(fluid_config.ny, self.dy)
        self.KX, self.KY = np.meshgrid(kx, ky)

        self.K2 = self.KX**2 + self.KY**2
        self.K2[0, 0] = 1  # avoid singularity at k=0

        # Solved-field state (populated by solve_velocity_field).
        # None until the first solve, so getters can fail loudly if called
        # out of order rather than silently returning stale/zero data.
        self.ux: np.ndarray | None = None
        self.uy: np.ndarray | None = None
        self.dux_dx: np.ndarray | None = None
        self.dux_dy: np.ndarray | None = None
        self.duy_dx: np.ndarray | None = None
        self.duy_dy: np.ndarray | None = None

    def _wrap_position(self, position: np.ndarray) -> np.ndarray:
        """Map a physical position into the periodic simulation box."""
        return np.array([
            ((position[0] + self.Lx / 2) % self.Lx) - self.Lx / 2,
            ((position[1] + self.Ly / 2) % self.Ly) - self.Ly / 2,
        ])


    @profiler.track
    def _build_sigma(self, swimmers: Sequence["Bacteria"]) -> np.ndarray:
        """Accumulate the regularised stresslet field from every swimmer
        in `swimmers` into a single (ny, nx, 2, 2) source tensor."""

        X, Y = self.X, self.Y
        dx, dy = self.dx, self.dy
        alpha = -1

        Sigma = np.zeros((self.ny, self.nx, 2, 2))

        for swimmer in swimmers:
            Xs, Ys = self._wrap_position(swimmer.X)
            P = swimmer.P

            dX = X - Xs
            dX -= self.Lx * np.round(dX / self.Lx)
            dY = Y - Ys
            dY -= self.Ly * np.round(dY / self.Ly)
            delta = np.exp(-(dX**2 + dY**2) / (2*self.sigma**2))
            delta_sum = np.sum(delta) * dx * dy
            if delta_sum <= 0 or not np.isfinite(delta_sum):
                raise RuntimeError(
                    f"Failed to normalize swimmer source at position {swimmer.X} "
                    f"(wrapped to {[Xs, Ys]})."
                )
            delta /= delta_sum

            S = alpha*np.outer(P, P)
            for i in range(2):
                for j in range(2):
                    Sigma[:, :, i, j] += S[i, j]*delta

        return Sigma

    @profiler.track
    def _stokes_solve(self, Sigma: np.ndarray):
        """Solve the (incompressible, periodic) Stokes equations for the
        given stresslet source tensor. Returns real-space ux, uy plus their
        Fourier-space representations (needed for cheap spectral gradients)."""

        KX, KY, K2 = self.KX, self.KY, self.K2
        mu = self.mu

        Shat = np.zeros_like(Sigma, dtype=complex)
        for i in range(2):
            for j in range(2):
                Shat[:, :, i, j] = np.fft.fft2(Sigma[:, :, i, j])

        Fx_hat = 1j*(KX*Shat[:, :, 0, 0] + KY*Shat[:, :, 0, 1])
        Fy_hat = 1j*(KX*Shat[:, :, 1, 0] + KY*Shat[:, :, 1, 1])

        k_dot_f = KX*Fx_hat + KY*Fy_hat
        Fx_hat -= KX*k_dot_f/K2
        Fy_hat -= KY*k_dot_f/K2

        ux_hat = Fx_hat/(mu*K2)
        uy_hat = Fy_hat/(mu*K2)
        ux_hat[0, 0] = 0
        uy_hat[0, 0] = 0

        ux = np.real(np.fft.ifft2(ux_hat))
        uy = np.real(np.fft.ifft2(uy_hat))

        return ux, uy, ux_hat, uy_hat

    def _grid_indices(self, position: np.ndarray) -> tuple[int, int]:
        """Nearest grid indices (y_idx, x_idx) for a physical position."""
        Xs, Ys = self._wrap_position(position)
        x_idx = int(np.argmin(np.abs(self.x - Xs)))
        y_idx = int(np.argmin(np.abs(self.y - Ys)))
        return y_idx, x_idx

    def _sample_periodic_field(self, field: np.ndarray, position: np.ndarray) -> float:
        """Sample a periodic field at a swimmer position."""
        Xs, Ys = self._wrap_position(position)
        x_idx = (Xs - self.x[0]) / self.dx
        y_idx = (Ys - self.y[0]) / self.dy
        return float(map_coordinates(field, [[y_idx], [x_idx]], order=1, mode="wrap")[0])

    def _solve_single_swimmer(self, swimmer: "Bacteria"):
        """Field due to one swimmer alone -- used to subtract self-induced
        flow when sampling with exclude_self=True. Same cost as a single
        call used to be, so exclude_self doesn't change overall complexity."""
        Sigma = self._build_sigma([swimmer])
        return self._stokes_solve(Sigma)

    @profiler.track
    def solve_velocity_field(self, swimmers: Sequence["Bacteria"]) -> None:
        """
        Solve Stokes flow for the entire population's combined stresslets,
        once per call (intended to be once per timestep). Stores the
        resulting velocity field and its spatial derivatives on self
        """

        Sigma = self._build_sigma(swimmers)
        ux, uy, ux_hat, uy_hat = self._stokes_solve(Sigma)

        self.ux, self.uy = ux, uy

        # Spectral derivatives: multiplication by i*k in Fourier space,
        # avoids any finite-differencing on the real-space field.
        KX, KY = self.KX, self.KY
        self.dux_dx = np.real(np.fft.ifft2(1j*KX*ux_hat))
        self.dux_dy = np.real(np.fft.ifft2(1j*KY*ux_hat))
        self.duy_dx = np.real(np.fft.ifft2(1j*KX*uy_hat))
        self.duy_dy = np.real(np.fft.ifft2(1j*KY*uy_hat))

    @profiler.track
    def get_fluid_velocity_for_swimmer(
        self, swimmer: "Bacteria", exclude_self: bool = False
    ) -> np.ndarray:
        """
        Gets the fluid velocity for the current swimmer. Can exclude the effects of the
        current swimemr on its own fluid flow if wanted.
        """
        if self.ux is None or self.uy is None:
            raise RuntimeError(
                "Fluid field not yet solved -- call solve_velocity_field() first."
            )

        u = np.array([
            self._sample_periodic_field(self.ux, swimmer.X),
            self._sample_periodic_field(self.uy, swimmer.X),
        ])

        if exclude_self:
            ux_self, uy_self, _, _ = self._solve_single_swimmer(swimmer)
            u_self = np.array([ux_self[y_idx, x_idx], uy_self[y_idx, x_idx]])
            u = u - u_self

        return u

    @profiler.track
    def get_del_fluid_velocity_for_swimmer(
        self, swimmer: "Bacteria", exclude_self: bool = True
    ) -> np.ndarray:
        """
        Sample the velocity gradient tensor grad_u[i, j] = d(u_i)/d(x_j)
        at `swimmer`'s location, from the solved field.

        Returns a (2, 2) array:
            [[dux/dx, dux/dy],
             [duy/dx, duy/dy]]
        """
        if self.dux_dx is None or self.dux_dy is None or self.duy_dx is None or self.duy_dy is None:
            raise RuntimeError(
                "Fluid field not yet solved -- call solve_velocity_field() first."
            )

        grad_u = np.array([
            [
                self._sample_periodic_field(self.dux_dx, swimmer.X),
                self._sample_periodic_field(self.dux_dy, swimmer.X),
            ],
            [
                self._sample_periodic_field(self.duy_dx, swimmer.X),
                self._sample_periodic_field(self.duy_dy, swimmer.X),
            ],
        ])

        if exclude_self:
            _, _, ux_hat_self, uy_hat_self = self._solve_single_swimmer(swimmer)
            KX, KY = self.KX, self.KY
            dux_dx_self = self._sample_periodic_field(np.real(np.fft.ifft2(1j*KX*ux_hat_self)), swimmer.X)
            dux_dy_self = self._sample_periodic_field(np.real(np.fft.ifft2(1j*KY*ux_hat_self)), swimmer.X)
            duy_dx_self = self._sample_periodic_field(np.real(np.fft.ifft2(1j*KX*uy_hat_self)), swimmer.X)
            duy_dy_self = self._sample_periodic_field(np.real(np.fft.ifft2(1j*KY*uy_hat_self)), swimmer.X)
            grad_u -= np.array([
                [dux_dx_self, dux_dy_self],
                [duy_dx_self, duy_dy_self],
            ])

        return grad_u

    def report(self):
        profiler.report()