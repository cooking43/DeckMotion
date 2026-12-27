"""Suppress the knee and ankle reference targets while preserving the loss denominator."""

from contextlib import contextmanager

import torch

REFERENCE_LEG_BODIES = frozenset(
    {
        "left_knee_link",
        "right_knee_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    }
)
REFERENCE_UPPER_BODIES = frozenset(
    {
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    }
)


def suppress_reference_leg_terms(prediction, target, names):
    """Replace only excluded predictions with detached, time-matched labels."""
    names = tuple(names)
    if (
        len(names) != 8
        or len(set(names)) != 8
        or set(names) != REFERENCE_LEG_BODIES | REFERENCE_UPPER_BODIES
    ):
        raise ValueError("Expected the audited eight native keybody names")
    if (
        prediction.ndim != 3
        or target.shape != (*prediction.shape[:2], 8, 3)
        or prediction.shape[-1] != 24
        or target.device != prediction.device
        or target.dtype != prediction.dtype
    ):
        raise ValueError("Expected matched reference head [B,T,24] and targets [B,T,8,3]")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Reference auxiliary tensors must be finite")
    exclude = torch.tensor(
        [name in REFERENCE_LEG_BODIES for name in names], device=prediction.device, dtype=torch.bool
    )
    raw = prediction.reshape(*prediction.shape[:2], 8, 3)
    return torch.where(exclude[None, None, :, None], target.detach(), raw).reshape_as(prediction)


class UpperBodyReferenceMixin:
    """Remove reference-only leg gradients during the native PPO update."""

    def _sequence_batches(self, num_mini_batches, num_epochs):
        for batch in super()._sequence_batches(num_mini_batches, num_epochs):
            if self._upper_body_reference_target is not None:
                raise RuntimeError("An earlier reference target is still active")
            if len(batch) != 16 or batch[14] is None:
                raise ValueError("Native PPO reference target is missing or has changed position")
            self._upper_body_reference_target = batch[14]
            start_calls = self._upper_body_reference_calls
            try:
                yield batch
            finally:
                self._upper_body_reference_target = None
            if self._upper_body_reference_calls != start_calls + 1:
                raise RuntimeError("Expected one reference-head call per PPO minibatch")

    @contextmanager
    def _upper_body_reference_hook(self):
        actor = self.accelerator.unwrap_model(self.actor)
        core = actor.actor_module
        if (
            not self.use_aux_state_pred
            or bool(getattr(core, "use_checkpointing", False))
            or getattr(core, "aux_ref_keybody_pos_head", None) is None
        ):
            raise ValueError("A single eager native reference auxiliary head is required")
        names = tuple(self.aux_state_pred_keybody_rel_pos_names)
        if set(names) != REFERENCE_LEG_BODIES | REFERENCE_UPPER_BODIES or len(names) != 8:
            raise ValueError("Reference keybody names differ from the audited experiment")
        self._upper_body_reference_target = None
        self._upper_body_reference_calls = 0

        def replace(_module, _inputs, output):
            if self._upper_body_reference_target is None:
                raise RuntimeError("Reference auxiliary forward has no matching PPO minibatch")
            self._upper_body_reference_calls += 1
            return suppress_reference_leg_terms(output, self._upper_body_reference_target, names)

        handle = core.aux_ref_keybody_pos_head.register_forward_hook(replace)
        try:
            yield
        finally:
            handle.remove()
            self._upper_body_reference_target = None

    def update(self):
        with self._upper_body_reference_hook():
            result = super().update()
        if self._upper_body_reference_calls == 0:
            raise RuntimeError("No PPO minibatch applied the upper-body reference mask")
        return result
