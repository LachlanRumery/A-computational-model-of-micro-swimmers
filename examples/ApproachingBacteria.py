from src.active_matter.bacteria import Bacteria, BacteriaConfig
from src.boundaries.Circular.circular_boundary import CircularBoundary, CircularBoundaryConfig
from src.fluid.fluid import Fluid
from src.fluid.fluid_config import FluidConditions
from src.simulation import Simulation, SimulationConditions, SimulationOutput
import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse

SAVE_DIR = "./approaching_bac"


def TwoApproachingBacteria(n=50, lubrication_torque_constant: float = 0.1):

    simulation_conditions = SimulationConditions(dt=1e-2, t=4, lubrication_force_active=True, stiffness_constant=1, lubrication_torque_constant=lubrication_torque_constant)
    simulation_output = SimulationOutput()

    fluid_config = FluidConditions(viscosity=1, nx=128, ny=128, Lx=20, Ly=20, sigma=0.5)
    fluid = Fluid(fluid_config)

    bac_1_orietnation = np.array([1.0, -1.0])
    bac_1_orietnation /= np.linalg.norm(bac_1_orietnation)

    bac_2_orietnation = np.array([1.0, 1.0])
    bac_2_orietnation /= np.linalg.norm(bac_2_orietnation)

    # Initial separation must be much larger than bacteria length (~6 units) to avoid overlap
    bacteria_config_1 = BacteriaConfig(initial_position=np.array([-10, 5]), D_r=0.02, D_t=0.02, U_0=5, initial_orientation=bac_1_orietnation, circle_count=n)
    bacteria_config_2 = BacteriaConfig(initial_position=np.array([-10, -5]), D_r=0.02, D_t=0.02, U_0=5, initial_orientation=bac_2_orietnation, circle_count=n)

    bacteria_1 = Bacteria(bacteria_config_1, simulation_conditions, fluid_config)
    bacteria_2 = Bacteria(bacteria_config_2, simulation_conditions, fluid_config)

    bacteria = [bacteria_1, bacteria_2]

    simulation = Simulation(SimulationConditions=simulation_conditions, SimulationOutput=simulation_output,
                             swimmers=bacteria, fluid=fluid, boundaries=[])

    simulation.run_simulation()

    # ---- combined nice figure ---------------------------------
    plot_nice_figure(simulation.file_path, dt=simulation_conditions.dt, n=n)

    return simulation


def plot_nice_figure(
    file_path,
    dt,
    bacteria_length=6,
    bacteria_width=1,
    n=None,
):
    """
    Single-column, two-row publication figure:
      (a) top: trajectory paths with final position/orientation as an ellipse
      (b) bottom: orientation angle theta(t) vs time for every swimmer
    """
    with h5py.File(file_path, "r") as f:
        positions = f["swimmers/position"][:]        # (n_frames, n_swimmers, 2)
        orientations = f["swimmers/orientation"][:]  # (n_frames, n_swimmers, 2)

    n_frames, n_swimmers, _ = orientations.shape
    time = np.arange(n_frames) * dt

    angles = np.arctan2(orientations[:, :, 1], orientations[:, :, 0])
    angles = np.unwrap(angles, axis=0)

    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "lines.linewidth": 1.2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })

    col_width = 3.4
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(col_width, col_width * 1.3),
        gridspec_kw={"height_ratios": [1, 1]},
    )

    # ---------------- (a) trajectory paths -----------------------------------
    for i in range(n_swimmers):
        traj = positions[:, i, :]
        ax_top.plot(traj[:, 0], traj[:, 1], color="black", linewidth=1.0)

    final_pos = positions[-1]
    final_ori = orientations[-1]
    for i in range(n_swimmers):
        x, y = final_pos[i]
        px, py = final_ori[i]
        angle = np.arctan2(py, px) * 180 / np.pi
        ellipse = Ellipse(
            (x, y), width=bacteria_length, height=bacteria_width,
            angle=angle, facecolor="steelblue", edgecolor="darkblue",
            linewidth=0.6, alpha=0.9, zorder=5,
        )
        ax_top.add_patch(ellipse)

    ax_top.set_xlim(-12, 12)
    ax_top.set_ylim(-12, 12)
    ax_top.set_aspect("equal")
    ax_top.set_xlabel(r"$x$")
    ax_top.set_ylabel(r"$y$")
    ax_top.tick_params(direction="in", top=True, right=True)

    # ---------------- (b) orientation vs time -------------------------------
    colors = ["steelblue", "darkorange", "seagreen", "firebrick"]
    for i in range(n_swimmers):
        ax_bot.plot(
            time, angles[:, i],
            label=f"Bacterium {i + 1}",
            color=colors[i % len(colors)],
        )
    ax_bot.set_xlabel(r"Time $t$")
    ax_bot.set_ylabel(r"$\theta(t)$ [rad]")
    ax_bot.legend(frameon=False, loc="best", handlelength=1.5)
    ax_bot.grid(True, alpha=0.25, linewidth=0.5)
    ax_bot.tick_params(direction="in", top=True, right=True)

    for ax, label in ((ax_top, "a)"), (ax_bot, "b)")):
        ax.text(
            -0.18, 1.02, label, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="left",
        )

    fig.align_ylabels([ax_top, ax_bot])
    fig.tight_layout(pad=0.6, h_pad=1.0)

    suffix = f"_{n}" if n is not None else ""
    save_path = f"{SAVE_DIR}/nice_figure{suffix}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")

TwoApproachingBacteria()