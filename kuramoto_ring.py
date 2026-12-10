"""Simulate the in-phase and one-winding states from proposal Section 4.

Run with `python kuramoto_ring.py` to write the figures next to this file
and compare the measured log-error slopes with Eq. (2).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


N = 12
K = 1.0
OMEGA = 1.0
FIT_START, FIT_END = 12.0, 30.0
PHASE_COLORMAP = "RdBu_r"


def kuramoto_rhs(_time, phases):
    """Evaluate Eq. (1) with the same coupling to each neighbor."""
    forward = np.roll(phases, -1) - phases
    backward = np.roll(phases, 1) - phases
    return OMEGA + K * (np.sin(forward) + np.sin(backward))


def simulate(time, q, perturbation):
    n = len(perturbation)
    target_gap = 2 * np.pi * q / n
    initial_phases = target_gap * np.arange(n) + perturbation
    solution = solve_ivp(
        kuramoto_rhs,
        (time[0], time[-1]),
        initial_phases,
        t_eval=time,
        method="DOP853",
        max_step=0.2,
        rtol=1e-12,
        atol=1e-13,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y


def initial_perturbation(n=N):
    spatial_angle = 2 * np.pi * np.arange(n) / n
    # Both runs get the same m=1 distortion and faster m=3 transient.
    return 0.10 * np.cos(spatial_angle) + 0.05 * np.cos(3 * spatial_angle)


def neighbor_gap_offsets(phases, q):
    """Return each bond's signed deviation from the target on [-pi, pi)."""
    target_gap = 2 * np.pi * q / len(phases)
    gap_error = np.roll(phases, -1, axis=0) - phases - target_gap
    return (gap_error + np.pi) % (2 * np.pi) - np.pi


def neighbor_gap_error(phases, q):
    """Compute the RMS angular error over all bonds, including the seam."""
    return np.sqrt(np.mean(neighbor_gap_offsets(phases, q)**2, axis=0))


def slow_eigenvalue(q):
    """Evaluate Eq. (2) for the slowest nonzero modes m=1 and m=N-1."""
    target_gap = 2 * np.pi * q / N
    return -4 * K * np.cos(target_gap) * np.sin(np.pi / N) ** 2


def plot_phase_gap_snapshots(time, perturbation, phases_by_q, output_dir):
    sites = np.arange(N)
    bonds = [f"{j}→{(j + 1) % N}" for j in sites]
    snapshot_indices = np.searchsorted(time, [0.0, 3.0, FIT_START])
    colors = ("#c44e24", "#286c9b", "#178760")
    markers = ("o", "s", "D")

    fig = plt.figure(figsize=(11, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.45))
    shift_axis = fig.add_subplot(grid[0, :])
    shift_axis.bar(sites, np.rad2deg(perturbation), width=0.55, color=colors[0])
    shift_axis.axhline(0, color="0.3", linewidth=0.8)
    shift_axis.set(title="Same initial phase shift in both runs",
                   xlabel="Oscillator index", ylabel="Phase shift (°)")
    shift_axis.set_xticks(sites)

    gap_axes = [fig.add_subplot(grid[1, column]) for column in range(2)]
    initial_offsets = np.rad2deg(neighbor_gap_offsets(phases_by_q[0][:, 0], 0))
    gap_half_range = np.ceil(np.max(np.abs(initial_offsets))) + 1
    for q, title, axis in zip((0, 1), ("In-phase synchrony", "Traveling wave"), gap_axes):
        target = 360 * q / N
        # Lift every bond's angle near the target, including the 11→0 bond.
        offsets = neighbor_gap_offsets(phases_by_q[q][:, snapshot_indices], q)
        gaps = target + np.rad2deg(offsets)
        axis.axhline(target, color="0.3", linestyle="--", label="Target gap")
        for index, gap, color, marker in zip(snapshot_indices, gaps.T, colors, markers):
            axis.plot(sites, gap, color=color, marker=marker, markersize=4,
                      label=f"$t={time[index]:g}$")
        axis.set(title=f"{title} ($q={q}$, target {target:g}°)",
                 xlabel="Neighbor bond", ylabel="Phase gap (°)",
                 ylim=(target - gap_half_range, target + gap_half_range))
        axis.set_xticks(sites, bonds, rotation=45, ha="right")
        axis.grid(axis="y", color="0.9", linewidth=0.7)

    handles, labels = gap_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    fig.savefig(output_dir / "kuramoto_phase_gap_snapshots.png", dpi=200)
    plt.close(fig)


def quarter_cycle_perturbation(a0, n=N):
    """Phase shifts whose gap errors from pi/2 are (2a0, -a0, -a0) repeated around the ring."""
    gap_errors = np.tile([2 * a0, -a0, -a0], n // 3)
    return np.r_[0.0, np.cumsum(gap_errors)[:-1]]


def plot_quarter_cycle_growth(output_dir, amplitudes=(0.01, 0.02, 0.04), a_max=0.3):
    """Compare the q=N/4 amplitude a(t)=e_0(t)/2 with the quadratic and reduced equations."""
    q = N // 4
    colors = ("#286c9b", "#178760", "#c44e24")
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    print(f"\nQuarter cycle: N={N}, q={q}, gap pattern (2a, -a, -a)")
    print("a0     t_end    simulated a   reduced a     quadratic a   pattern error")
    for a0, color in zip(amplitudes, colors):
        # Stop where the quadratic prediction reaches a_max, before its blow-up at 1/(1.5 K a0).
        t_end = (1 - a0 / a_max) / (1.5 * K * a0)
        time = np.linspace(0.0, t_end, 400)
        gap_errors = neighbor_gap_offsets(simulate(time, q, quarter_cycle_perturbation(a0)), q)
        amplitude = gap_errors[0] / 2
        # The (2a, -a, -a) pattern should be preserved exactly.
        pattern_error = max(np.max(np.abs(gap_errors[0::3] / 2 - amplitude)),
                            np.max(np.abs(gap_errors[1::3] + amplitude)),
                            np.max(np.abs(gap_errors[2::3] + amplitude)))
        reduced = solve_ivp(lambda _t, a: K * (np.cos(a) - np.cos(2 * a)), (0.0, t_end), [a0],
                            t_eval=time, method="DOP853", rtol=1e-12, atol=1e-14).y[0]
        quadratic = a0 / (1 - 1.5 * K * a0 * time)
        print(f"{a0:<6g} {t_end:7.2f}   {amplitude[-1]:.6f}      {reduced[-1]:.6f}      "
              f"{quadratic[-1]:.6f}      {pattern_error:.1e}")

        axis.semilogy(time, amplitude, color=color, linewidth=2.6, label=rf"$a_0={a0:g}$ simulation")
        axis.semilogy(time[::25], reduced[::25], "o", color="0.15", markersize=4, markerfacecolor="none",
                      zorder=3, label=r"Reduced $\dot a=K(\cos a-\cos 2a)$" if a0 == amplitudes[0] else None)
        axis.semilogy(time, quadratic, "--", color="0.15", linewidth=1.1, zorder=4,
                      label=r"Quadratic $a_0/(1-\frac{3}{2}Ka_0t)$" if a0 == amplitudes[0] else None)

    axis.set(title=rf"Growth at the quarter cycle ($N={N}$, $q={q}$)", xlabel="Time",
             ylabel=r"Amplitude $a(t)=e_0(t)/2$ (rad)")
    axis.grid(axis="y", which="both", color="0.9", linewidth=0.7)
    handles, labels = axis.get_legend_handles_labels()
    order = [0, 3, 4, 1, 2]  # simulations first, then the two predictions
    axis.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=9, loc="lower right")
    fig.savefig(output_dir / "kuramoto_quarter_cycle_growth.png", dpi=200)
    plt.close(fig)


def fit_recovery_time(n, q=1, amplitude=0.01, decay_times=3.0, points=301):
    """Fit the slow recovery time of a twist from a small pure m=1 perturbation."""
    rate = -4 * K * np.cos(2 * np.pi * q / n) * np.sin(np.pi / n) ** 2
    predicted = 1 / abs(rate)
    time = np.linspace(0.0, decay_times * predicted, points)
    perturbation = amplitude * np.cos(2 * np.pi * np.arange(n) / n)
    error = neighbor_gap_error(simulate(time, q, perturbation), q)
    # Skip the first half decay time so the fit uses only the settled slope.
    window = time >= 0.5 * predicted
    slope, _ = np.polyfit(time[window], np.log(error[window]), 1)
    return -1 / slope, predicted


def plot_recovery_time_vs_ring_size(output_dir, sizes=(12, 18, 24, 36, 48, 72, 96), q=1):
    """Compare fitted recovery times with 1/|lambda_1| and the N^2 asymptote on log-log axes."""
    print(f"\nRecovery time vs ring size (q={q}, m=1 perturbation)")
    print("N    fitted tau     predicted tau   relative error")
    fitted = []
    for n in sizes:
        tau, predicted = fit_recovery_time(n, q)
        fitted.append(tau)
        print(f"{n:<4d} {tau:12.6f}   {predicted:12.6f}    {abs(tau / predicted - 1):.1e}")

    sizes_fine = np.geomspace(sizes[0], sizes[-1], 200)
    predicted_fine = 1 / (4 * K * np.cos(2 * np.pi * q / sizes_fine) * np.sin(np.pi / sizes_fine) ** 2)
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.loglog(sizes_fine, predicted_fine, color="0.15", linewidth=1.4,
                label=r"Spectral prediction $1/|\lambda_1|$")
    axis.loglog(sizes_fine, sizes_fine**2 / (4 * np.pi**2 * K), "--", color="0.55", linewidth=1.2,
                label=r"Slope-2 reference $N^2/(4\pi^2K)$")
    axis.loglog(sizes, fitted, "o", color="#c44e24", markersize=7, label="Fitted from simulation")
    axis.set(title=rf"Slow recovery time of the one-winding wave ($q={q}$)",
             xlabel="Ring size $N$", ylabel=r"Recovery time $\tau_N$")
    axis.set_xticks(sizes, [str(n) for n in sizes])
    axis.minorticks_off()
    axis.grid(which="major", color="0.9", linewidth=0.7)
    axis.legend()
    fig.savefig(output_dir / "kuramoto_recovery_time_vs_ring_size.png", dpi=200)
    plt.close(fig)


def main():
    output_dir = Path(__file__).resolve().parent
    time = np.linspace(0.0, 40.0, 2001)
    perturbation = initial_perturbation()
    fit_window = (time >= FIT_START) & (time <= FIT_END)
    fit_time = time[fit_window]
    fit_start_index = np.flatnonzero(fit_window)[0]

    heatmaps, heat_axes = plt.subplots(
        2, 1, figsize=(9, 5.6), sharex=True, layout="constrained"
    )
    recovery, error_axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    error_axis.axvspan(FIT_START, FIT_END, color="0.92", zorder=0, label="Fit window")

    print(f"N={N}, K={K:g}, omega={OMEGA:g}, fit window=[{FIT_START:g}, {FIT_END:g}]")
    print("q  fitted slope    Eq. (2) slope   relative error   check")
    rate_checks = []
    phases_by_q = {}
    for q, title, color, axis in zip(
        (0, 1), ("In-phase synchrony", "Traveling wave"), ("C0", "C1"), heat_axes
    ):
        phases = simulate(time, q, perturbation)
        phases_by_q[q] = phases
        heatmap = axis.pcolormesh(
            time, np.arange(N), np.cos(phases), shading="nearest",
            cmap=PHASE_COLORMAP, vmin=-1, vmax=1,
        )
        axis.set(title=f"{title} ($q={q}$)", ylabel="Oscillator index", xlim=(0, time[-1]))
        axis.set_yticks([0, 3, 6, 9, 11])

        error = neighbor_gap_error(phases, q)
        fitted_slope, _ = np.polyfit(fit_time, np.log(error[fit_window]), 1)
        predicted_slope = slow_eigenvalue(q)
        relative_error = abs(fitted_slope / predicted_slope - 1)
        agrees = relative_error < 1e-3
        rate_checks.append(agrees)
        print(f"{q}  {fitted_slope: .9f}   {predicted_slope: .9f}   "
              f"{relative_error:>13.5%}   {'PASS' if agrees else 'FAIL'}")

        reference = error[fit_start_index] * np.exp(predicted_slope * (time - fit_time[0]))
        error_axis.semilogy(time, error, color=color, linewidth=2.3, label=rf"$q={q}$ simulation")
        error_axis.semilogy(
            time, reference, "--", color="0.15", linewidth=1.2,
            label="Eq. (2) slowest-mode prediction" if q == 0 else None,
        )

    heat_axes[-1].set_xlabel("Time")
    heatmaps.colorbar(heatmap, ax=heat_axes, label=r"$\cos\theta_j(t)$")
    heatmaps.savefig(output_dir / "kuramoto_space_time.png", dpi=200)
    plt.close(heatmaps)

    error_axis.set(
        title="Recovery of neighbor phase gaps",
        xlabel="Time",
        ylabel="RMS phase-gap error (rad)",
        xlim=(0, time[-1]),
    )
    error_axis.grid(axis="y", color="0.85", linewidth=0.7)
    error_axis.legend()
    recovery.savefig(output_dir / "kuramoto_neighbor_gap_error.png", dpi=200)
    plt.close(recovery)

    plot_phase_gap_snapshots(time, perturbation, phases_by_q, output_dir)
    plot_quarter_cycle_growth(output_dir)
    plot_recovery_time_vs_ring_size(output_dir)

    if not all(rate_checks):
        raise RuntimeError("A fitted slope differed from Eq. (2) by at least 0.1%.")


if __name__ == "__main__":
    main()
