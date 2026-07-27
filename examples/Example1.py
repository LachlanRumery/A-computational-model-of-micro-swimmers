from src.active_matter.bacteria import Bacteria, BacteriaConfig
from src.boundaries.Circular.circular_boundary import CircularBoundary, CircularBoundaryConfig
from src.fluid.fluid import Fluid
from src.fluid.fluid_config import FluidConditions
from src.simulation import Simulation, SimulationConditions, SimulationOutput
import numpy as np


def Example1():
    """
    Spawns a disk inside a disk - with bacteria in the region between the disks.
    """
    
    # boundaries
    outer_boundary_config = CircularBoundaryConfig(radius=5, centre=(0, 0), k_collision=0.2)
    outer_boundary = CircularBoundary(outer_boundary_config)

    inner_boundary_config = CircularBoundaryConfig(radius=1, centre=(0, 0), k_collision=0.2)
    inner_boundary = CircularBoundary(inner_boundary_config)

    print("======================")
    print("Boundary Configuration")
    print("======================")
    print("INNER BOUNDARY")
    print(inner_boundary_config.__str__())
    print("OUTER BOUNDARY")
    print(outer_boundary_config.__str__())
    print("======================")

    # fluid
    fluid_config = FluidConditions(viscosity=1, nx=256, ny=256, Lx=10, Ly=10, sigma=0.2)
    fluid = Fluid(fluid_config)

    print("Fluid Configuration")
    print("======================")
    print(fluid_config.__str__())
    print("======================")


    # simulation
    simulation_conditions = SimulationConditions(dt=0.01, t=0.1, lubrication_force_active=False)
    simulation_output = SimulationOutput()

    # bacteria
    bacteria_config = BacteriaConfig()
    bacteria = [Bacteria(bacteria_config, simulation_conditions, fluid_config)]

    simulation = Simulation(SimulationConditions=simulation_conditions, SimulationOutput=simulation_output, 
                            swimmers=bacteria, fluid=fluid, boundaries=[outer_boundary, inner_boundary])
    
    simulation.run_simulation()