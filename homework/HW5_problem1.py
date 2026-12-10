import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

mu, rho = 0.32, 30
end_time = 300.0


def A(x):
    return 2 * np.sqrt(x) * (x / 3 - 1)


def main():
    b = 1 / mu
    draw_region = True
    if not 1 / 3 < mu < 1 / 2:
        print("Skipping trapping region: the formula requires 1/3 < mu < 1/2.")
        draw_region = False
    else:
        rho_min = (b - 1) / (-A(b))
        if rho <= rho_min:
            print(f"Skipping trapping region: for mu={mu:g} it requires "
                  f"rho > {rho_min:.6g}.")
            draw_region = False

    def upper_boundary(x):
        return rho * (A(b) - A(x)) + b - np.maximum(1, x)

    def rhs(t, state):
        # u = sqrt(x) and log_y = log(y) resolve the low-y part of the cycle.
        u, log_y = state
        x = u**2
        return (x * (1 - mu * x) - np.exp(log_y)) / 2, rho * (x - 1)

    y_focus = 1 - mu
    # Start at x=1, slightly above the unstable equilibrium.
    solution = solve_ivp(
        rhs,
        (0, end_time),
        (1, np.log(1.05 * y_focus)),
        dense_output=True,
        max_step=0.08,
        rtol=1e-9,
        atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    t = np.union1d(np.linspace(0, end_time, 6001), solution.t)
    u = solution.sol(t)[0]
    u, log_y = solution.sol(t)
    fig, (phase, trace) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(rf"Tokamak oscillation for $\mu={mu:g}$ and $\rho={rho:g}$")

    x_max = (u**2).max()
    if draw_region:
        a = brentq(upper_boundary, 0, 1)
        boundary_x = np.r_[np.linspace(a, 1, 250), np.linspace(1, b, 250)[1:]]
        boundary_y = np.maximum(0, upper_boundary(boundary_x))
        phase.fill_between(boundary_x, 0, boundary_y, color="tab:blue", alpha=0.18,
                           label="Trapping region")
        phase.plot(boundary_x, boundary_y, color="tab:blue", linewidth=1)
        x_max = max(x_max, b)
    phase.plot(u**2, np.exp(log_y), color="tab:orange", label="Trajectory")
    phase.plot(1, y_focus, "k.", label="Unstable equilibrium")
    phase.set(xlabel="x", ylabel="y", xlim=(0, 1.03 * x_max), ylim=(0, None))
    phase.legend()

    trace.plot(t, u**2, color="tab:orange")
    trace.set(xlabel="Scaled time", ylabel=r"$x(t)$")

    plt.show()


if __name__ == "__main__":
    main()
