"""Generate a reference overview or inspect one closed-loop rollout."""

import numpy as np
from matplotlib.figure import Figure

from deckmotion.evaluation.metrics import ARMS, DT, HEIGHT_LIMIT, LEGS, score

INK = "#193048"
BLUE = "#276cba"
TEAL = "#008170"
ORANGE = "#c35224"


def _panels(title, subtitle):
    fig = Figure(figsize=(12, 6.4), facecolor="white")
    fig.text(0.07, 0.92, title, color=INK, fontsize=19, weight="bold")
    fig.text(0.07, 0.865, subtitle, color="#536a80", fontsize=11)
    grid = fig.add_gridspec(
        3,
        2,
        width_ratios=[1, 1.4],
        left=0.07,
        right=0.97,
        bottom=0.11,
        top=0.755,
        wspace=0.25,
        hspace=0.73,
    )
    path = fig.add_subplot(grid[:, 0])
    charts = [fig.add_subplot(grid[k, 1]) for k in range(3)]
    for ax in [path, *charts]:
        ax.set_axisbelow(True)
        ax.grid(color="#e0e8ef", linewidth=0.65)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#4a6075", length=0, labelsize=9)
        ax.set_facecolor("#f6f9fb")
    path.set_aspect("equal", adjustable="datalim")
    path.set_xlabel("World x (m)", color=INK)
    path.set_ylabel("World y (m)", color=INK)
    charts[-1].set_xlabel("Time (s)", color=INK)
    return fig, path, charts


def _line(ax, time, values, label, color):
    ax.plot(time, values, color=color, lw=1.4, label=label)


def _label(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10, weight="bold")
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        ax.legend(
            handles,
            labels,
            loc="lower right",
            bbox_to_anchor=(1, 1.02),
            borderaxespad=0,
            frameon=False,
            ncol=2,
            fontsize=9,
            handlelength=1.5,
        )


def _path(ax, root, color, label):
    _line(ax, root[:, 0], root[:, 1], label, color)
    ax.scatter(*root[0, :2], color=color, marker="o", edgecolor="white", s=48, zorder=3)
    ax.scatter(*root[-1, :2], color=color, marker="X", edgecolor="white", s=75, zorder=3)


def reference_plot(clip):
    """Plot the session-frame H1-2 reference and its measured deck targets."""
    motion = clip.load_robot()
    deck = clip.load_platform()
    root = motion["ref_root_pos"]
    time = np.arange(clip.length) * DT
    fig, path, charts = _panels(
        "Motion reference and deck targets",
        f"{clip.clip_key}    /    {clip.length:,} reference frames    /    {time[-1]:.2f} s"
        "    /    Circle marks the start, cross marks the end",
    )
    _path(path, root, BLUE, "Reference")
    _label(path, "Pelvis path")
    angles = np.rad2deg(deck["gimbal_rad"][deck["valid"]])
    ticks = np.flatnonzero(deck["valid"].ravel()) * DT / 4
    _line(charts[0], ticks, angles[:, 0], "Roll", BLUE)
    _line(charts[0], ticks, angles[:, 1], "Pitch", ORANGE)
    _label(charts[0], "Deck targets (degrees)")
    _line(charts[1], time, root[:, 2], "Height", TEAL)
    _label(charts[1], "Pelvis height (m)")
    speed = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1) / DT
    _line(charts[2], time[1:], speed, "Speed", BLUE)
    _label(charts[2], "Horizontal pelvis speed (m/s)")
    for chart in charts:
        chart.set_xlim(0, time[-1])
    return fig


def trajectory_plot(trace):
    """Compare the full recording with its time-aligned reference."""
    result = score(trace)
    t = trace["time_s"]
    robot, ref = [trace[f"{k}_body_world"][:, 0] for k in ("robot", "reference")]
    fig, path, charts = _panels(
        "Closed-loop motion tracking",
        f"{trace['clip']}    /    {trace['mode']}    /    {t[-1]:.2f} s"
        "    /    Circle marks the start, cross marks the end",
    )
    _path(path, ref, TEAL, "Reference")
    _path(path, robot, BLUE, "Robot")
    _label(path, "Pelvis path")
    error = robot - ref
    _line(charts[0], t, np.linalg.norm(error[:, :2], axis=1), "Error", BLUE)
    _label(charts[0], "Horizontal pelvis error (m)")
    _line(charts[1], t, np.abs(error[:, 2]), "Error", BLUE)
    charts[1].axhline(HEIGHT_LIMIT, ls="--", lw=1.2, color=ORANGE, label="0.25 m")
    _label(charts[1], "Absolute height error (m)")
    joint_error = np.abs(trace["robot_joint_pos"] - trace["reference_joint_pos"])
    joints = list(trace["joint_names"])
    for names, label, color in ((LEGS, "Legs", ORANGE), (ARMS, "Arms", TEAL)):
        ids = [joints.index(name) for name in names]
        _line(charts[2], t, joint_error[:, ids].mean(axis=1), label, color)
    _label(charts[2], "Joint MAE (rad)")
    for chart in charts:
        chart.set_ylim(bottom=0)
        chart.set_xlim(0, t[-1])
        chart.axvspan(t[result["real_input"]["states"] - 1], t[-1], color=ORANGE, alpha=0.13)
    return fig
