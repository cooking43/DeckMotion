"""Per-clip tracking metrics. All positions are in meters in a shared world frame."""

from pathlib import Path

import numpy as np

DT = 0.02
FUTURE = 5
HEIGHT_LIMIT = 0.25


def _paired(parts, suffix):
    return tuple(f"{side}_{part}_{suffix}" for side in ("left", "right") for part in parts)


UPPER = _paired(("shoulder_roll", "elbow", "wrist_yaw"), "link")
LEGS = _paired(
    ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"),
    "joint",
)
ARMS = _paired(
    (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    ),
    "joint",
)
POINTS = ("pelvis", "torso_link") + _paired(
    ("hip_yaw", "knee", "ankle_roll", "shoulder_yaw", "elbow", "wrist_yaw"), "link"
)


COMMANDS = {
    "Pelvis-1": ("pelvis",),
    "Keypoint-3": ("pelvis",) + _paired(("wrist_yaw",), "link"),
    "Keypoint-5": ("pelvis",) + _paired(("wrist_yaw",), "link") + _paired(("ankle_roll",), "link"),
    "UpperBody-6": UPPER,
    "UpperBody-Mobile-7": ("pelvis",) + UPPER,
    "WholeBody-14": ("pelvis",)
    + _paired(("hip_roll", "knee", "ankle_roll"), "link")
    + ("torso_link",)
    + UPPER,
}


def load_trajectory(path):
    with np.load(Path(path), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def synthetic_count(n):
    """How many of each action's next five targets lie beyond state n-1?"""
    return np.maximum(0, np.arange(n - 1) + FUTURE - (n - 1))


def _validate(trace):
    if str(trace["mode"]) not in COMMANDS:
        raise ValueError("Unknown command mode")
    frames = np.asarray(trace["reference_frame"])
    if (
        frames.ndim != 1
        or frames.dtype.kind not in "iu"
        or len(frames) < FUTURE + 2
        or not np.array_equal(frames, np.arange(len(frames)))
        or len(frames) != int(trace["source_frames"])
    ):
        raise ValueError("Expected every source frame in order, starting at zero")
    n = len(frames)
    bodies, joints = tuple(trace["body_names"]), tuple(trace["joint_names"])
    if (
        len(bodies) != 28
        or len(set(bodies)) != 28
        or bodies[0] != "pelvis"
        or set(bodies)
        != {"pelvis", "torso_link"} | {name.replace("_joint", "_link") for name in LEGS + ARMS}
        or len(joints) != 27
        or set(joints) != set(LEGS + ARMS + ("torso_joint",))
    ):
        raise ValueError("Missing or duplicate H1-2 body or joint names")
    for key, shape in {
        "time_s": (n,),
        "robot_body_world": (n, 28, 3),
        "reference_body_world": (n, 28, 3),
        "robot_joint_pos": (n, 27),
        "reference_joint_pos": (n, 27),
        "deck_xyz_xyzw": (n, 7),
        "actions": (n - 1, 27),
    }.items():
        value = np.asarray(trace[key])
        if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError(f"Expected finite floating-point {key} with shape {shape}")
    if not np.allclose(trace["time_s"], DT * frames, rtol=0, atol=1e-6):
        raise ValueError("Expected one continuous 50 Hz interval")
    if not np.array_equal(trace["synthetic_future_count"], synthetic_count(n)):
        raise ValueError("Synthetic preview coverage differs from the five-frame protocol")
    for key in ("terminated", "truncated"):
        flags = np.asarray(trace[key])
        if flags.dtype != np.bool_ or flags.shape != (n - 1,):
            raise ValueError(f"Expected one raw {key} flag per control step")
    if np.any(np.abs(np.linalg.norm(trace["deck_xyz_xyzw"][:, 3:], axis=1) - 1) > 1e-4):
        raise ValueError("Expected unit deck quaternions")
    return bodies, joints


def _first(flags, offset=0):
    ids = np.flatnonzero(flags)
    return int(ids[0] + offset) if len(ids) else None


def _span(trace, bodies, joints, stop):
    # Preserve HoloMotion's native per-frame precision before reducing each clip.
    robot = trace["robot_body_world"][:stop]
    ref = trace["reference_body_world"][:stop]
    native_error = np.linalg.norm(robot - ref, axis=2).mean(axis=1) * 1000
    native_joint = np.abs(
        trace["robot_joint_pos"][:stop] - trace["reference_joint_pos"][:stop]
    ).mean(axis=1)
    root_step = np.diff(robot[:, 0], axis=0) - np.diff(ref[:, 0], axis=0)
    root_velocity = np.linalg.norm(root_step, axis=1).mean(dtype=np.float64)
    delta = robot.astype(np.float64) - ref.astype(np.float64)
    targets = COMMANDS[str(trace["mode"])]
    selected = delta[:, [bodies.index(k) for k in targets]]
    pelvis = delta[:, 0]
    joint_error = np.abs(
        trace["robot_joint_pos"][:stop].astype(np.float64)
        - trace["reference_joint_pos"][:stop].astype(np.float64)
    )
    # Inverse quaternion rotation of the *full* error before projecting into the deck.
    q = trace["deck_xyz_xyzw"][:stop, 3:].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    xyz = -q[:, :3]
    cross = 2 * np.cross(xyz, pelvis)
    local = pelvis + q[:, 3:] * cross + np.cross(xyz, cross)
    plane = np.linalg.norm(local[:, :2], axis=1)
    upper = delta[:, [bodies.index(k) for k in UPPER]]
    points = delta[1:, [bodies.index(k) for k in POINTS]]
    world_14 = np.linalg.norm(points, axis=2).mean()
    points[:, :, :2] -= pelvis[1:, None, :2]
    height = np.abs(pelvis[:, 2])
    return {
        "states": stop,
        "actions": stop - 1,
        "world_xy_m": float(np.linalg.norm(pelvis[:, :2], axis=1).mean()),
        "deck_horizontal_error_m": float(plane.mean()),
        "deck_horizontal_rms_m": float(np.sqrt(np.mean(plane**2))),
        "global_body_position_error_mm": float(native_error.mean(dtype=np.float64)),
        "command_error_mm": float(np.linalg.norm(selected, axis=2).mean() * 1000),
        "upper_six_point_error_mm": float(np.linalg.norm(upper, axis=2).mean() * 1000),
        "joint_mae_rad": float(native_joint.mean(dtype=np.float64)),
        "leg_joint_mae_rad": float(joint_error[:, [joints.index(k) for k in LEGS]].mean()),
        "arm_joint_mae_rad": float(joint_error[:, [joints.index(k) for k in ARMS]].mean()),
        "root_velocity_error_mm_per_frame": float(root_velocity * 1000),
        "root_velocity_error_m_per_s": float(root_velocity / DT),
        "world_14_error_mm": float(world_14 * 1000),
        "xy_aligned_14_error_mm": float(np.linalg.norm(points, axis=2).mean() * 1000),
        "max_height_error_m": float(height.max()),
        "first_height_violation_frame": _first(height > HEIGHT_LIMIT),
        "first_termination_frame": _first(trace["terminated"][: stop - 1], offset=1),
        "first_timeout_frame": _first(trace["truncated"][: stop - 1], offset=1),
    }


def score(trace):
    """Keep the state reached by the final fully observed preview in both spans."""
    bodies, joints = _validate(trace)
    n = len(trace["reference_frame"])
    return {
        "real_input": _span(trace, bodies, joints, n - FUTURE + 1),
        "full_clip": _span(trace, bodies, joints, n),
    }
