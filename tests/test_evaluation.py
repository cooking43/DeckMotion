"""Deterministic CPU checks for evaluation without Isaac Lab or downloaded assets."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from deckmotion.evaluation.actor import check_observations, read_bundle
from deckmotion.evaluation.aggregate import aggregate
from deckmotion.evaluation.metrics import COMMANDS, DT, score, synthetic_count
from deckmotion.visualization.plots import trajectory_plot

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def trajectory(clip="a", session="s1", n=12):
    robot = yaml.safe_load((CONFIGS / "robot/h1_2.yaml").read_text())["robot"]
    return {
        "actor_sha256": "a" * 64,
        "role": "student",
        "leg": "full_leg",
        "seed": 1,
        "split": "test",
        "mode": "Pelvis-1",
        "clip": clip,
        "session": session,
        "source_frames": n,
        "reference_frame": np.arange(n),
        "time_s": np.arange(n) * DT,
        "body_names": robot["body_names"],
        "joint_names": robot["dof_names"],
        "reference_body_world": np.zeros((n, 28, 3)),
        "robot_body_world": np.zeros((n, 28, 3)),
        "robot_joint_pos": np.zeros((n, 27)),
        "reference_joint_pos": np.zeros((n, 27)),
        "deck_xyz_xyzw": np.tile([0.0, 0, 0, 0, 0, 0, 1], (n, 1)),
        "actions": np.zeros((n - 1, 27)),
        "synthetic_future_count": synthetic_count(n),
        "terminated": np.zeros(n - 1, bool),
        "truncated": np.zeros(n - 1, bool),
    }


def test_modes_are_identical_to_training():
    cfg = yaml.safe_load((CONFIGS / "environment/scene.yaml").read_text())
    assert cfg["link_observation"]["mask"]["mode_candidates"] == {
        key: list(links) for key, links in COMMANDS.items()
    }


def test_positions_and_rolling_end():
    trace = trajectory()
    trace["robot_body_world"][:, :, :2] = [0.03, 0.04]
    trace["robot_body_world"][8:, 0, 2] = 0.26
    trace["robot_joint_pos"][:, :12] = 0.05
    trace["terminated"][7] = True
    report = score(trace)
    real = report["real_input"]
    full = report["full_clip"]
    assert real["states"] == 8 and real["actions"] == 7
    assert real["world_xy_m"] == pytest.approx(0.05)
    assert real["global_body_position_error_mm"] == pytest.approx(50)
    assert real["command_error_mm"] == pytest.approx(50)
    assert real["xy_aligned_14_error_mm"] == pytest.approx(0)
    assert real["leg_joint_mae_rad"] == pytest.approx(0.05)
    assert real["arm_joint_mae_rad"] == 0
    assert real["first_height_violation_frame"] is None
    assert real["first_termination_frame"] is None
    assert full["first_height_violation_frame"] == full["first_termination_frame"] == 8
    assert full["command_error_mm"] > 50
    assert len(trajectory_plot(trace).axes) == 4


def test_frame_difference_and_deck_projection():
    trace = trajectory()
    trace["robot_body_world"][:, 0, 2] = trace["time_s"]
    trace["deck_xyz_xyzw"][:, 3:] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    result = score(trace)["full_clip"]
    assert result["world_xy_m"] == 0
    assert result["deck_horizontal_error_m"] == pytest.approx(trace["time_s"].mean())
    assert result["root_velocity_error_m_per_s"] == pytest.approx(1)
    assert result["root_velocity_error_mm_per_frame"] == pytest.approx(20)


@pytest.mark.parametrize(
    "field",
    [
        "time_s",
        "reference_frame",
        "robot_body_world",
        "deck_xyz_xyzw",
        "synthetic_future_count",
        "actions",
        "joint_names",
        "terminated",
    ],
)
def test_incomplete_or_corrupt_trajectory(field):
    trace = trajectory()
    trace[field] = trace[field][:-1]
    with pytest.raises(ValueError):
        score(trace)


def test_strict_threshold_and_nonfinite():
    trace = trajectory()
    trace["robot_body_world"][:, 0, 2] = 0.25
    assert score(trace)["full_clip"]["first_height_violation_frame"] is None
    trace["actions"][-1, 2] = np.nan
    with pytest.raises(ValueError, match="actions"):
        score(trace)


def test_complete_session_balanced_aggregate():
    expected = {
        name: SimpleNamespace(length=12, session_id="s1" if name != "c" else "s2") for name in "abc"
    }
    traces = [trajectory(c, item.session_id) for c, item in expected.items()]
    traces[2]["robot_body_world"][:, 0, 0] = 1.0
    report = aggregate(traces, expected)
    assert report["real_input"]["session_balanced_mean"]["world_xy_m"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="coverage"):
        aggregate(traces[:-1], expected)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate(traces + traces[:1], expected)
    traces[1]["seed"] = 2
    with pytest.raises(ValueError, match="seed"):
        aggregate(traces, expected)


def test_paper_distance_pools_all_frames_within_session():
    a = trajectory("a", "s1", n=12)
    b = trajectory("b", "s1", n=8)
    c = trajectory("c", "s2", n=12)
    # Only the four states reached with held previews contribute. The first
    # session has 4 m over 20 frames. The second session has zero error.
    b["robot_body_world"][-4:, 0, 0] = 1.0
    c["robot_body_world"][-1, 0, 2] = 0.26
    expected = {
        item["clip"]: SimpleNamespace(length=item["source_frames"], session_id=item["session"])
        for item in (a, b, c)
    }
    report = aggregate([a, b, c], expected)
    assert report["real_input"]["session_balanced_mean"]["world_xy_m"] == 0
    assert report["full_clip"]["session_balanced_mean"]["world_xy_m"] == pytest.approx(0.125)
    assert report["paper_horizontal_by_session_mm"] == {"s1": 200, "s2": 0}
    assert report["paper_horizontal_mm"] == pytest.approx(100)
    assert report["height_pass_pct"] == pytest.approx(200 / 3)


def test_observation_contract():
    check_observations(np.zeros((2, 1372), dtype=np.float32))
    for invalid in [
        np.zeros((2, 1372)),
        np.empty((0, 1372), np.float32),
        np.zeros((1, 1371), np.float32),
        np.full((2, 1372), np.inf, np.float32),
    ]:
        with pytest.raises(ValueError, match="finite float32"):
            check_observations(invalid)


def test_wrong_role_or_file(tmp_path):
    manifest = tmp_path / "actor.json"
    row = {"role": "teacher", "leg": "full_leg", "seed": 1, "sha256": "0" * 64}
    manifest.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="student"):
        read_bundle(tmp_path)
    manifest.write_text(json.dumps(dict(row, role="student")))
    (tmp_path / "model.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="weights"):
        read_bundle(tmp_path)
