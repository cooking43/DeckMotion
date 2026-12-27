"""Check the teacher features, masked KL and no-leg reference gradients on CPU."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from deckmotion.algorithms.distillation import teacher_platform_and_load, teacher_to_student_kl
from deckmotion.algorithms.legs import (
    REFERENCE_LEG_BODIES,
    REFERENCE_UPPER_BODIES,
    suppress_reference_leg_terms,
)
from deckmotion.environments.labels import collect_simulator_labels


def test_reset_contact_is_masked_even_if_sensor_still_has_force():
    class Scene(dict):
        pass

    scene = Scene()
    q = torch.tensor([[1.0, 0, 0, 0]]).expand(2, -1)
    scene["robot"] = SimpleNamespace(data=SimpleNamespace(root_quat_w=q))
    scene["platform"] = SimpleNamespace(
        body_names=["deck"],
        data=SimpleNamespace(body_link_quat_w=q[:, None], body_link_ang_vel_w=torch.zeros(2, 1, 3)),
    )
    scene.sensors = {}
    for side, normal in [("left", 100.0), ("right", 300.0)]:
        scene.sensors[f"deck_contact_{side}"] = SimpleNamespace(
            body_names=[f"{side}_ankle_roll_link"],
            cfg=SimpleNamespace(filter_prim_paths_expr=["{ENV_REGEX_NS}/Platform/deck"]),
            data=SimpleNamespace(force_matrix_w=torch.tensor([0, 0, normal]).expand(2, 1, 1, 3)),
        )
    env = SimpleNamespace(scene=scene, _platform_ticks=torch.tensor([0, 4]), paired_start_tick=0)
    labels = teacher_platform_and_load(*collect_simulator_labels(env))
    torch.testing.assert_close(
        labels, torch.tensor([[0.0, 0, 1, 0, 0, 0, 0, 0, 0], [0.0, 0, 1, 0, 0, 0, 0.25, 0.75, 1]])
    )


def test_forward_kl_and_gradients_ignore_padded_tokens():
    mask = torch.tensor([[True, False], [True, True]])
    mu_t = torch.ones(2, 2, 27, requires_grad=True)
    std_t = torch.full_like(mu_t, 0.5, requires_grad=True)
    mu_s = torch.zeros_like(mu_t, requires_grad=True)
    std_s = torch.ones_like(mu_t, requires_grad=True)
    with torch.no_grad():
        mu_t[~mask] = torch.nan
    kl = teacher_to_student_kl(mu_t, std_t, mu_s, std_s, mask)
    expected = torch.distributions.kl_divergence(
        torch.distributions.Normal(mu_t[mask], std_t[mask]),
        torch.distributions.Normal(mu_s[mask], std_s[mask]),
    )
    torch.testing.assert_close(kl, expected.sum(-1).mean())
    kl.backward()
    assert mu_t.grad is None and std_t.grad is None
    assert not mu_s.grad[~mask].any()
    assert (mu_s.grad[mask] < 0).all()


def test_no_leg_suppresses_only_reference_leg_targets():
    names = sorted(REFERENCE_LEG_BODIES | REFERENCE_UPPER_BODIES)
    prediction = torch.ones((1, 2, 24), requires_grad=True)
    target = torch.zeros((1, 2, 8, 3))
    result = suppress_reference_leg_terms(prediction, target, names)
    result.square().mean().backward()
    for i, name in enumerate(names):
        assert bool(prediction.grad.reshape_as(target)[:, :, i].any()) == (
            name in REFERENCE_UPPER_BODIES
        )
