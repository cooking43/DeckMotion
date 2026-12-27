"""CPU checks against independent SciPy rotations and native packing."""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("holomotion.src.motion_tracking.link_observation")
from holomotion.src.motion_tracking.link_actor_packing import (
    pack_link_actor_observation,
)
from holomotion.src.motion_tracking.link_observation import (
    LinkObservationInput,
    build_link_observation,
)
from scipy.spatial.transform import Rotation

from deckmotion.environments.geometry import inject


def pack(actor):
    return pack_link_actor_observation(torch.zeros((len(actor.link_mask), 87)), actor, dof_count=27)


def sample(angles, *, robots=None, common_shift=(0.0, 0.0, 0.0), yaw=0):
    body = Rotation.from_euler("ZYX", angles, degrees=True)
    world = Rotation.from_euler("Z", yaw, degrees=True)
    q = torch.tensor((world * body).as_quat()[:, [3, 0, 1, 2]], dtype=torch.float32)
    count = len(q)
    shift = torch.tensor(common_shift)
    now = (
        torch.tensor(world.apply(np.array([1.0, 0.2, 0.9])), dtype=torch.float32).expand(count, 3)
        + shift
    )
    if robots is None:
        robots = [[1.10, 0.14, 0.72]] * count
    actual = torch.tensor(world.apply(robots), dtype=torch.float32) + shift
    advance = torch.tensor(world.apply([0.011, -0.009, 0.002]), dtype=torch.float32)
    pos = now[:, None, None, :] + torch.arange(1, 6)[None, :, None, None] * advance
    actor = build_link_observation(
        LinkObservationInput(
            reference_link_pos=pos.expand(count, 5, 14, 3),
            reference_link_quat_wxyz=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(count, 5, 14, 4),
            reference_root_pos=now,
            robot_root_quat_wxyz=q,
            robot_link_pos_local=torch.zeros(count, 14, 3),
            robot_link_quat_local_wxyz=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(count, 14, 4),
        )
    )
    return actor, now, actual, q


ANGLES = [(0, 0, 0), (90, 0, 0), (-180, 0, 0), (117, -18, 14), (0, 90, 0)]


def test_analytic_preview_tilt_and_packing():
    actor, ref, robot, q = sample(ANGLES)
    original_obs = pack(actor)
    feedback = inject(actor, ref, robot, q)
    after = feedback.actor
    torch.testing.assert_close(pack(actor), original_obs, rtol=0, atol=0)
    assert after.target_pos is actor.target_pos
    assert torch.equal(after.flat_reference_command, actor.flat_reference_command)
    assert torch.equal(after.position_error[:, :, 1:], actor.position_error[:, :, 1:])
    changed = pack(after) != original_obs
    assert changed.shape == (5, 1372)
    allowed = torch.zeros_like(changed)
    # 107 current + 5*42 targets, followed by term-major errors.
    for i in range(5):
        allowed[:, 317 + 42 * i : 320 + 42 * i] = True
    assert not changed[~allowed].any()
    assert torch.all(changed.any(-1))
    world = Rotation.from_euler("ZYX", ANGLES, degrees=True)
    diff = world.apply(feedback.correction_local.numpy())
    np.testing.assert_allclose(diff, np.tile([-0.1, 0.06, 0.0], (5, 1)), atol=1e-7)
    assert abs(feedback.correction_local[-1, 2].item()) > 0.09
    for k in range(5):
        encoded = after.position_error[:, k, 0]
        expected = np.array([-0.1, 0.06, 0.0]) + (k + 1) * np.array([0.011, -0.009, 0.002])
        np.testing.assert_allclose(
            world.apply(encoded.numpy()), np.tile(expected, (5, 1)), atol=3e-7
        )
    reverse = inject(actor, ref, 2 * ref - robot, -q)
    torch.testing.assert_close(reverse.correction_local, -feedback.correction_local)
    changed_z = robot.clone()
    changed_z[:, 2] += 1.0
    assert torch.equal(pack(inject(actor, ref, changed_z, q).actor), pack(after))
    assert torch.equal(pack(inject(actor, ref, robot, q, enabled=False).actor), original_obs)
    assert torch.equal(pack(inject(actor, ref, ref, q).actor), original_obs)


@pytest.mark.parametrize("yaw", [1, -90, 170, -180])
def test_common_rotation_translation(yaw):
    a = inject(*sample(ANGLES))
    b = inject(*sample(ANGLES, common_shift=(3.0, 9.0, 0.0), yaw=yaw))
    torch.testing.assert_close(a.correction_local, b.correction_local, atol=2e-6, rtol=0)
    torch.testing.assert_close(a.actor.position_error, b.actor.position_error, atol=2e-6, rtol=0)


def test_no_dead_band_or_clipping():
    a = inject(*sample([(0, 0, 0)] * 2, robots=[[1.001, 0.2, 0.3], [-3.5, 0.2, 0.3]]))
    torch.testing.assert_close(
        a.correction_local[:, 0],
        torch.tensor([-0.001, 4.5]),
        atol=1e-7,
        rtol=0,
    )
    assert int(a.changed.sum()) == 10


@pytest.mark.parametrize("index", [1, 2, 3])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_positions_or_quaternions(index, bad):
    args = list(sample(ANGLES))
    args[index][0, 0] = bad
    with pytest.raises(ValueError):
        inject(*args)


def test_refuse_broadcast_double_noised_or_invalid_mask():
    a, ref, robot, q = sample(ANGLES)
    with pytest.raises(ValueError, match="robot_root_w"):
        inject(a, ref, robot[:1], q)
    with pytest.raises(ValueError, match="orientation"):
        inject(a, ref, robot, 0 * q)
    with pytest.raises(ValueError, match="FK"):
        inject(inject(a, ref, robot, q).actor, ref, robot, q)
    with pytest.raises(ValueError, match="mask"):
        inject(replace(a, effective_mask=a.effective_mask * 0.5), ref, robot, q)
    with pytest.raises(ValueError, match="offsets"):
        inject(replace(a, time_offsets=a.time_offsets + 1), ref, robot, q)
    with pytest.raises(TypeError):
        inject(a, ref, robot, q, enabled=1)
