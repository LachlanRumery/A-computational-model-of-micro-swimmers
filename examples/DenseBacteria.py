from active_matter.bacteria import Bacteria, BacteriaConfig
from boundaries.Circular.circular_boundary import CircularBoundary, CircularBoundaryConfig
from fluid.fluid import Fluid
from fluid.fluid_config import FluidConditions
from src.simulation import Simulation, SimulationConditions, SimulationOutput
import numpy as np


def DenseBacteriaDisk(N):
    """
    Spawns a high-density suspension of rod-shaped bacteria
    (length ~6, width ~1) inside a circular domain.
    Note that the visualisation of the produced results should be done
    via a seperate script.
    """

    # ======================
    # Boundary
    # ======================

    domain_radius = 20.0

    outer_boundary_config = CircularBoundaryConfig(
        radius=domain_radius,
        centre=(0, 0),
        k_collision=0.2
    )
    outer_boundary = CircularBoundary(outer_boundary_config)

    print("======================")
    print("Boundary Configuration")
    print("======================")
    print(outer_boundary_config.__str__())
    print("======================")


    # ======================
    # Fluid
    # ======================

    fluid_config = FluidConditions(
        viscosity=1,
        nx=128,
        ny=128,
        Lx=int(2*domain_radius),
        Ly=int(2*domain_radius),
        sigma=0.5
    )
    fluid = Fluid(fluid_config) # type: ignore

    print("Fluid Configuration")
    print("======================")
    print(fluid_config.__str__())
    print("======================")


    # ======================
    # Simulation
    # ======================

    simulation_conditions = SimulationConditions(
        dt=0.01,
        t=30,
        lubrication_force_active=True,
        stiffness_constant=1
    )

    simulation_output = SimulationOutput(path='./compar_of_density', name=f"{N}_bac")

    # ======================
    # Bacteria
    # ======================

    bacteria = []


    rng = np.random.default_rng(5)
    radii = domain_radius * np.sqrt(rng.random(N)) - 4
    angles = rng.uniform(0.0, 2.0 * np.pi, N)
    spawn_positions = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    orientation_angles = rng.uniform(0.0, 2.0 * np.pi, N)

    for position, angle in zip(spawn_positions, orientation_angles):
        ori = np.array([np.cos(angle), np.sin(angle)])

        bacteria_config = BacteriaConfig(
            initial_orientation=ori,
            initial_position=position,
            U_0=5,
            D_r=0.2,
            D_t=0.2
        )

        b = Bacteria(
            bacteria_config,
            simulation_conditions,
            fluid_config
        )

        bacteria.append(b)

    sim = Simulation(SimulationConditions=simulation_conditions, SimulationOutput=simulation_output,
                     swimmers=bacteria, fluid=fluid, boundaries=[outer_boundary]) # pyright: ignore[reportArgumentType]
    sim.run_simulation()
    print("Saved simulation to:", sim.file_path)