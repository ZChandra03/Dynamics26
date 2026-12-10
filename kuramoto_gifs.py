"""Render the two 36-oscillator GIFs used in the presentation.

Run `python kuramoto_gifs.py` to write kuramoto_q0.gif and kuramoto_q1.gif
next to this file. The model and perturbation come from kuramoto_ring.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from kuramoto_ring import OMEGA, PHASE_COLORMAP, initial_perturbation, neighbor_gap_offsets, simulate


N = 36
SCALE = 6
FPS = 24
PERIOD = 2 * np.pi / OMEGA
OUTPUT_DIR = Path(__file__).resolve().parent
SITE_ANGLES = 2 * np.pi * np.arange(N) / N
PERTURBATION = SCALE * initial_perturbation(N)


def clock_coordinates(angle):
    """Place phase zero at twelve o'clock, increasing clockwise."""
    return np.column_stack((np.sin(angle), np.cos(angle)))


def plot_neighbor_gaps(axis, target_gap, gap_tick, color):
    """Set up the bond-by-bond phase-gap graph and return its live trace."""
    sites = np.arange(N)
    bond_ticks = np.linspace(0, N - 1, 8, dtype=int)
    labels = [f"{j}→{(j + 1) % N}" for j in bond_ticks]
    gap_range = 1.2 * gap_tick
    axis.axhline(target_gap, color="0.40", linestyle="--", linewidth=1.2)
    trace, = axis.plot(sites, np.full(N, target_gap), "o-", color=color,
                       linewidth=1.5, markersize=48 / N)
    axis.set(xlim=(-0.45, N - 0.55),
             ylim=(target_gap - gap_range, target_gap + gap_range),
             ylabel="Phase gap (°)", xlabel="Neighbor bond")
    axis.set_xticks(bond_ticks, labels, rotation=45, ha="right", fontsize=8)
    axis.set_yticks([target_gap - gap_tick, target_gap, target_gap + gap_tick])
    axis.grid(axis="y", color="0.9", linewidth=0.7)
    return trace


def render_q0():
    """In-phase ring in the lab frame: one undisturbed cycle, then 12 cycles of recovery."""
    color = "#1f77b4"
    laps = 12
    before = np.linspace(-PERIOD, 0.0, FPS, endpoint=False)
    after = np.linspace(0.0, laps * PERIOD, laps * FPS + 1)
    frame_time = np.r_[before, after]

    phases = simulate(after, 0, PERTURBATION)
    gap_offsets = np.rad2deg(neighbor_gap_offsets(phases, 0))
    gap_tick = 5 * max(1, np.ceil(np.max(np.abs(gap_offsets)) / 5))
    gaps = np.column_stack((np.zeros((N, len(before))), gap_offsets))
    activity = np.cos(np.column_stack((np.zeros(N)[:, None] + OMEGA * before, phases)).T)

    fig, ((ring_axis,), (gap_axis,)) = plt.subplots(
        2, 1, figsize=(7.6, 7.1), squeeze=False, gridspec_kw={"height_ratios": [2.1, 1]}
    )
    fig.subplots_adjust(left=0.10, right=0.87, bottom=0.19, top=0.85, hspace=0.24)
    fig.suptitle(f"Phase recovery in a {N}-oscillator ring ({SCALE}× initial phase shift)",
                 fontsize=16, y=0.976)
    status = fig.text(0.5, 0.917, "", ha="center", fontsize=11)

    disk_radius = 0.9 * np.sin(np.pi / N)
    centers = clock_coordinates(SITE_ANGLES)
    ring_axis.set(title="In-phase synchrony ($q=0$)", xlim=(-1.48, 1.48), ylim=(-1.36, 1.36),
                  aspect="equal")
    ring_axis.set_axis_off()
    ring_axis.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="0.8", linewidth=1.2))
    disks = PatchCollection([Circle(center, disk_radius) for center in centers],
                            cmap=PHASE_COLORMAP, norm=Normalize(-1, 1), edgecolors="0.56", zorder=2)
    ring_axis.add_collection(disks)
    site_ticks = np.arange(0, N, 3)
    for site, (x, y) in zip(site_ticks, (0.92 - disk_radius) * centers[site_ticks]):
        ring_axis.text(x, y, str(site), ha="center", va="center", fontsize=7, color="0.32")
    ring_axis.text(0, 0.09, "Largest gap error", ha="center", fontsize=9)
    readout = ring_axis.text(0, -0.06, "", ha="center", va="center", fontsize=12,
                             color=color, fontweight="bold")
    trace = plot_neighbor_gaps(gap_axis, 0, gap_tick, color)

    color_axis = fig.add_axes((0.87, 0.44, 0.018, 0.41))
    fig.colorbar(disks, cax=color_axis, ticks=np.linspace(-1, 1, 5), label=r"$\cos\theta_j(t)$")
    fig.legend(handles=[Line2D([], [], color=color, label="$q=0$ simulation"),
                        Line2D([], [], color="0.40", linestyle="--", label="Target gap")],
               loc="lower center", bbox_to_anchor=(0.5, 0.018), ncols=2, frameon=False)

    def update(frame):
        t = frame_time[frame]
        if frame < len(before):
            status.set_text("Before the perturbation   ·   The oscillators are in phase")
        else:
            status.set_text(f"After the perturbation   ·   $t={t:.1f}$   ·   {t / PERIOD:.2f} cycles")
        disks.set_array(activity[frame])
        trace.set_ydata(gaps[:, frame])
        readout.set_text(f"{np.max(np.abs(gaps[:, frame])):.2f}°")

    animation = FuncAnimation(fig, update, frames=len(frame_time), interval=1000 / FPS)
    animation.save(OUTPUT_DIR / "kuramoto_q0.gif", writer=PillowWriter(fps=FPS), dpi=105)
    plt.close(fig)
    print("Wrote kuramoto_q0.gif")


def extremum_positions(phases, phase_level):
    """Locate one phase-level crossing per frame by interpolating between sites."""
    turn = 2 * np.pi
    # The q=1 lift increases by one turn at the periodic seam.
    extended = np.vstack((phases, phases[0] + turn))
    cycles = (extended - phase_level) / turn
    nearest_turn = np.rint(cycles)
    # Count a crossing exactly at a site only once, including at the seam.
    cycles = np.where(np.abs(cycles - nearest_turn) < 1e-12, nearest_turn, cycles)
    turns = np.floor(cycles)
    crossings = np.diff(turns, axis=0)
    if np.any(np.sum(np.abs(crossings), axis=0) != 1):
        raise ValueError("Expected one crossing of the specified phase in each frame.")

    left_site = np.argmax(crossings != 0, axis=0)
    frame = np.arange(phases.shape[1])
    left = extended[left_site, frame]
    right = extended[left_site + 1, frame]
    level = phase_level + turn * np.maximum(turns[left_site, frame], turns[left_site + 1, frame])
    fraction = (level - left) / (right - left)
    return (left_site + fraction) * turn / N


def offset_label(angle):
    degrees = abs(np.rad2deg(angle))
    if degrees < 0.05:
        return "0.0°"
    return f"{degrees:.1f}° {'CW' if angle > 0 else 'CCW'}"


def render_q1():
    """Traveling wave: peak and valley positions versus an unperturbed wave, 6 laps, slowed 3×
    (first lap after the perturbation slowed a further 2×), with the neighbor gaps below."""
    laps = 6
    frames_per_lap = 3 * FPS
    before = np.linspace(-PERIOD, 0, frames_per_lap, endpoint=False)
    first_lap = np.linspace(0, PERIOD, 2 * frames_per_lap, endpoint=False)
    remaining = np.linspace(PERIOD, laps * PERIOD, (laps - 1) * frames_per_lap + 1)
    after = np.r_[first_lap, remaining]
    time = np.r_[before, after]
    phases = simulate(after, q=1, perturbation=PERTURBATION)
    steady = SITE_ANGLES[:, None] + OMEGA * before
    activity = np.cos(np.column_stack((steady, phases)))

    levels = (0, np.pi)
    expected = np.array(levels)[:, None] - OMEGA * time
    after_extrema = np.array([extremum_positions(phases, level) for level in levels])
    actual = np.column_stack((expected[:, :len(before)], after_extrema))
    offsets = (actual - expected + np.pi) % (2 * np.pi) - np.pi

    fig = plt.figure(figsize=(7.6, 9.0))
    axis = fig.add_axes((0.08, 0.31, 0.84, 0.57))
    gap_axis = fig.add_axes((0.14, 0.079, 0.72, 0.165))
    target_gap = 360 / N
    gap_offsets = np.rad2deg(neighbor_gap_offsets(phases, q=1))
    gap_tick = 5 * max(1, np.ceil(np.max(np.abs(gap_offsets)) / 5))
    gaps = target_gap + np.column_stack((np.zeros((N, len(before))), gap_offsets))
    gap_trace = plot_neighbor_gaps(gap_axis, target_gap, gap_tick, "#c44e24")
    gap_axis.set_title(f"Neighbor phase gaps · target {target_gap:g}°", fontsize=11)

    fig.suptitle("Traveling-wave peak and valley", y=0.972, fontsize=17)
    status = fig.text(0.5, 0.919, "", ha="center", fontsize=11)
    axis.set(xlim=(-1.74, 1.74), ylim=(-1.74, 1.74), aspect="equal")
    axis.set_axis_off()

    measured_radius, target_radius = 1.23, 1.55
    axis.add_patch(Circle((0, 0), 1, fill=False, edgecolor="0.82"))
    axis.add_patch(Circle((0, 0), measured_radius, fill=False, edgecolor="0.61"))
    axis.add_patch(Circle((0, 0), target_radius, fill=False, edgecolor="0.61", linestyle="--"))
    base = plt.get_cmap(PHASE_COLORMAP)
    # With limits [-1, 1], the flat white band spans [-0.5, 0.5].
    palette = LinearSegmentedColormap.from_list("wide_white", [
        (0.00, base(0.00)), (0.07, base(0.25)), (0.14, base(0.38)),
        (0.25, "white"), (0.75, "white"),
        (0.86, base(0.62)), (0.93, base(0.75)), (1.00, base(1.00)),
    ])
    disk_radius = 0.9 * np.sin(np.pi / N)
    disks = PatchCollection(
        [Circle(center, disk_radius) for center in clock_coordinates(SITE_ANGLES)],
        cmap=palette, clim=(-1, 1), edgecolors="0.57", linewidths=0.8, zorder=2,
    )
    axis.add_collection(disks)
    for site in range(0, N, 3):
        x, y = 0.84 * clock_coordinates(SITE_ANGLES[site])[0]
        axis.text(x, y, str(site), ha="center", va="center", fontsize=9, color="0.38")

    axis.text(0, 0.36, f"$q=1$ · {N} oscillators", ha="center", fontsize=12)
    axis.text(0, 0.15, "Position relative to target", ha="center", fontsize=10, color="0.3")
    colors = (palette(1.0), palette(0.0))
    artists = []
    for index, (name, color) in enumerate(zip(("Peak", "Valley"), colors)):
        connector, = axis.plot([], [], "--", color=color, alpha=0.6, linewidth=1, zorder=3)
        arc, = axis.plot([], [], color=color, alpha=0.72, linewidth=3, zorder=3)
        target, = axis.plot([], [], "o", markersize=10, markerfacecolor="white",
                            markeredgecolor=color, markeredgewidth=2, zorder=4)
        measured, = axis.plot([], [], "o", markersize=10, markerfacecolor=color,
                              markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        readout = axis.text(0, -0.04 - index * 0.19, "", fontsize=13, color=color,
                            ha="center", va="center")
        artists.append((name, connector, arc, target, measured, readout))

    fig.legend(
        handles=[
            Line2D([], [], color="0.35", marker="o", label="Inner track · simulated"),
            Line2D([], [], color="0.35", linestyle="--", marker="o", markerfacecolor="white",
                   label="Outer track · unperturbed"),
            Line2D([], [], color=colors[0], marker="o", linestyle="none", label="Peak"),
            Line2D([], [], color=colors[1], marker="o", linestyle="none", label="Valley"),
        ],
        loc="center", bbox_to_anchor=(0.5, 0.296), ncols=2, frameon=False,
    )

    def update(frame):
        t = time[frame]
        if frame < len(before):
            status.set_text("Before the perturbation · The markers are aligned")
        else:
            status.set_text(f"After the {SCALE}× perturbation · $t={t:.1f}$ · {t / PERIOD:.2f} wave laps")
        disks.set_array(activity[:, frame])
        gap_trace.set_ydata(gaps[:, frame])

        for index, (name, connector, arc, target, measured, readout) in enumerate(artists):
            nominal_angle = expected[index, frame]
            offset = offsets[index, frame]
            direction = clock_coordinates(nominal_angle)[0]
            connector.set_data((np.array([measured_radius, target_radius])[:, None] * direction).T)
            target.set_data((target_radius * direction).reshape(2, 1))
            measured.set_data((measured_radius * clock_coordinates(nominal_angle + offset)).T)
            arc_angles = np.linspace(nominal_angle, nominal_angle + offset, 25)
            arc.set_data((measured_radius * clock_coordinates(arc_angles)).T)
            readout.set_text(f"{name}  {offset_label(offset)}")

    animation = FuncAnimation(fig, update, frames=len(time), interval=1000 / FPS)
    animation.save(OUTPUT_DIR / "kuramoto_q1.gif", writer=PillowWriter(fps=FPS), dpi=105)
    plt.close(fig)
    print("Wrote kuramoto_q1.gif")


if __name__ == "__main__":
    render_q0()
    render_q1()
