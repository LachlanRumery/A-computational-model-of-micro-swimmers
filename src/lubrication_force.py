from active_matter.bacteria import Bacteria
import numpy as np
from profiler.profiler import Profiler

profiler = Profiler()

@profiler.track
def _local_tangent_2d(circles: np.ndarray, i: int) -> np.ndarray:
    """
    Central-difference tangent estimate at circle i along the medial axis,
    one-sided at the chain ends. circles: (N, 3) array [x, y, radius],
    ordered head-to-tail (as produced by Bacteria._create_circles).
    """
    n = len(circles)
    if i == 0:
        t = circles[1, :2] - circles[0, :2]
    elif i == n - 1:
        t = circles[-1, :2] - circles[-2, :2]
    else:
        t = circles[i + 1, :2] - circles[i - 1, :2]
    return t / np.linalg.norm(t)


@profiler.track
def _local_curvature_radius(a: float, b: float, cos2_theta: float) -> float:
    """
    Local radius of curvature of an ellipse (semi-major a, semi-minor b)
    at the angle theta between the local tangent and the contact normal.
    """
    sin2_theta = 1.0 - cos2_theta
    return (a ** 2 * sin2_theta + b ** 2 * cos2_theta) ** 1.5 / (a * b)


@profiler.track
def calculate_lubrication_force(
    swimmer: "Bacteria",
    other: "Bacteria",
    mu: float,
    epsilon_min: float = 1e-3,
    epsilon_max: float = 0.5,
    lubrication_force_constant: float = 500,
    lubrication_torque_constant: float = 0.1
) -> tuple[np.ndarray, float]:
    """
    Computes the lubrication force and torque on `swimmer` due to `other`.

    Relative approach velocity uses only each bacterium's propulsion velocity
    (U_0 * P).

    Returns (zeros, 0.0) if the pair is outside contact range or the
    circle search fails to find a valid pair.
    """

    i_star, j_star, gap = swimmer.closest_circle_pair(other)
    if i_star < 0 or j_star < 0:
        return np.zeros(2), 0.0

    c_i = swimmer.circles[i_star, :2]
    c_j = other.circles[j_star, :2]

    sep_vec = c_j - c_i
    sep_dist = np.linalg.norm(sep_vec)
    if sep_dist < 1e-12:
        return np.zeros(2), 0.0  # coincident centres, shouldn't occur physically
    n_hat = sep_vec / sep_dist

    # Local tangents and curvature-based radii at the contact circles.
    t_i = _local_tangent_2d(swimmer.circles, i_star)
    t_j = _local_tangent_2d(other.circles, j_star)

    cos2_i = np.dot(t_i, n_hat) ** 2
    cos2_j = np.dot(t_j, n_hat) ** 2

    a_i, b_i = swimmer.length / 2.0, swimmer.width / 2.0
    a_j, b_j = other.length / 2.0, other.width / 2.0

    R_i = _local_curvature_radius(a_i, b_i, cos2_i)
    R_j = _local_curvature_radius(a_j, b_j, cos2_j)
    R_eff = 1.0 / (1.0 / R_i + 1.0 / R_j)

    # Dimensionless gap, regularised against the 1/epsilon singularity
    # as bodies approach contact.
    epsilon = max(gap / R_eff, epsilon_min)
    if epsilon > swimmer.length * 1.2:
        return np.zeros(2), 0.0

    # Relative approach velocity
    v_self = swimmer.U_0 * swimmer.P
    v_other = other.U_0 * other.P
    rel_vel = v_self - v_other
    gdot_n = np.dot(rel_vel, n_hat)

    if gap < 1e-3:
        return np.zeros(2), 0
    f_lub_mag: float = -6 * np.sqrt(2) * np.pi * mu * gdot_n * np.sqrt(R_eff / max(gap, -gap)) / lubrication_force_constant 
    f_lub = f_lub_mag * n_hat

    r_arm = c_i - swimmer.X
    torque = lubrication_torque_constant * (r_arm[0] * f_lub[1] - r_arm[1] * f_lub[0])

    # Extreme error handling
    if f_lub_mag > 50000:
            print(
        f"\n--- Lubrication pair: circle {i_star} (swimmer) vs circle {j_star} (other) ---\n"
        f"  gap        = {gap:.6e}\n"
        f"  R_i, R_j   = {R_i:.6e}, {R_j:.6e}\n"
        f"  R_eff      = {R_eff:.6e}\n"
        f"  cos2_i,j   = {cos2_i:.4f}, {cos2_j:.4f}\n"
        f"  epsilon    = {epsilon:.6e}"
        f"{'  [CLAMPED at epsilon_min]' if gap / R_eff < epsilon_min else ''}\n"
        f"  gdot_n     = {gdot_n:.6e}\n"
        f"  f_lub_mag  = {f_lub_mag:.6e}\n"
        f"  force      = ({f_lub[0]:.6e}, {f_lub[1]:.6e})\n"
        f"  r_arm      = ({r_arm[0]:.6e}, {r_arm[1]:.6e})\n"
        f"  torque     = {torque:.6e}\n"
        f"---------------------------------------------------------------\n"
        )
    return f_lub, torque

def report_lubrication():
    profiler.report()