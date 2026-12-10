import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root


def rossler(t, u):
    x, y, z = u
    return -y - z, x + 0.2*y, 0.2 + z*(x - 5.7)


def section(t, u):
    return u[1]


section.direction = -1  # At y = 0, y' = x.


def solve(u, t):
    return solve_ivp(rossler, (0, t), u, events=section, max_step=0.1,
                     rtol=1e-10, atol=1e-12)


# (a, b) Simulate and discard the transient.
sol = solve([1, 0, 0], 2200)
ax = plt.figure().add_subplot(projection="3d")
ax.plot(*sol.y[:, (sol.t > 200) & (sol.t < 500)], lw=0.7)
ax.set(xlabel="x", ylabel="y", zlabel="z", title="Rössler attractor")
ax.figure.savefig("rossler_attractor.png", dpi=200, bbox_inches="tight")

crossings = sol.y_events[0][sol.t_events[0] > 200]
x, _, z = crossings.T
print(f"{len(x)} section crossings")

# (c, d) Plot the section data and the degree-12 fits.
P = Polynomial.fit(x[:-1], x[1:], 12)
Q = Polynomial.fit(x, z, 12)
grid = np.linspace(x.min(), x.max(), 5001)
for u, v, fit, label, name in [(x, z, Q, "$z_n$", "rossler_section_z"),
                               (x[:-1], x[1:], P, "$x_{n+1}$", "rossler_return_map")]:
    fig, ax = plt.subplots()
    ax.plot(u, v, ".", ms=3)
    ax.plot(grid, fit(grid), lw=1)
    ax.set(xlabel="$x_n$", ylabel=label)
    fig.savefig(f"{name}.png", dpi=200, bbox_inches="tight")


def iterate(s, k):
    for _ in range(k):
        s = P(s)
    return s


def kth_return(xz, k):
    s, z0 = xz
    sol = solve([s, 0, z0], 8*k)
    # Event 0 is the initial point, already on the section.
    return sol.y_events[0][k, [0, 2]]


# (e, f) Find one representative per cycle and plot each orbit.
ax = plt.figure().add_subplot(projection="3d")
for k in (1, 2, 3):
    def residual(s):
        return iterate(s, k) - s

    values = residual(grid)
    brackets = np.flatnonzero(values[:-1]*values[1:] <= 0)
    for i in brackets:
        s = brentq(residual, grid[i], grid[i + 1])
        cycle = np.array([iterate(s, j) for j in range(k)])
        if s > cycle.min() or np.any(np.isclose(cycle[1:], s, atol=1e-7, rtol=0)):
            continue

        # Refine the polynomial estimate using the actual return map.
        fixed = root(lambda xz: kth_return(xz, k) - xz, [s, Q(s)], tol=1e-9)
        if np.linalg.norm(fixed.fun) > 1e-8:
            raise RuntimeError(f"Could not refine the period-{k} orbit")
        x0, z0 = fixed.x
        orbit = solve([x0, 0, z0], 8*k)
        period = orbit.t_events[0][k]
        points = np.column_stack((orbit.y[:, orbit.t < period], orbit.y_events[0][k]))
        print(f"k={k}: (x, y, z)=({x0:.8f}, 0, {z0:.8f}), T={period:.8f}")
        ax.plot(*points, label=f"k={k}, x₀={x0:.2f}")

ax.set(xlabel="x", ylabel="y", zlabel="z", title="Periodic orbits")
ax.legend()
ax.figure.savefig("rossler_periodic_orbits.png", dpi=200, bbox_inches="tight")
plt.show()
