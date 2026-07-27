# Configuration
```py
class FluidConditions:
    viscosity: float # fluid visocistiy
    nx: int # this refers to the number of grids used for the fluid
    ny: int # as above but vertical
    Lx: int # the domain in x
    Ly: int # the domain in y
    sigma: float # effects how the fluid goes from grid -> swimmer. leave at 0.5
```

```py
class SimulationConditions:
    dt: float # timestep size
    t: float  # total time
    lubrication_force_active: bool = True # using lubrication force
    lubrication_epsilon_max: float = 0.5 # max R/h
    stiffness_constant: float = 0.3 # how stiff collisions are
    lubrication_force_constant: float = 500 # all lubrication forces are divided by 500 to avoid blowout
    lubrication_torque_constant: float = 0.1 # T = torque_cosntant * (r @ F)
```

```py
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
    U_0: float = 1                                              # swimming speed
```

# Boundaries
For a custom boundary you must just implement the below class.

```py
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
        """ Enforce the boundary with the wall"""
        pass

    @abstractmethod
    def effect_on_swimmer(self, swimmer) -> tuple[np.ndarray, float]:
        """
        Returns a force and a torque that should be applied to the swimmer.    
        """
    
    @abstractmethod
    def report(self):
        pass
```

If you do not wish to implement a method you can just call return 0s for its expected return type.

# Results
To view the results you will have to write a script that goes through the .h5 file to produce a nice figure.

```
/
├── time                        (T)
├── swimmers
│   ├── position                (T, N, 2)
│   └── orientation             (T, N, 2)
└── fluid
    ├── velocity_x              (T, nx, ny)
    └── velocity_y              (T, nx, ny)
```
