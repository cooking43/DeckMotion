"""Own one Isaac application and one scene per process."""

import gc
import weakref
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch


class _Session:
    app = None
    learner = None

    def create(self, cls, cfg, output, *, is_offline_eval=False):
        from isaaclab.app import AppLauncher

        if self.app is not None:
            raise RuntimeError("A simulation session supports only one scene")

        owner = self

        class Launcher(AppLauncher):
            def __init__(self, *args, **kwargs):
                kwargs["fast_shutdown"] = False
                super().__init__(*args, **kwargs)
                owner.app = self.app

        # HoloMotion imports the launcher lazily inside _setup_environment.
        with patch.object(import_module("isaaclab.app"), "AppLauncher", Launcher, create=True):
            self.learner = cls(
                cfg.env,
                cfg.algo.config,
                log_dir=str(output),
                headless=True,
                is_offline_eval=is_offline_eval,
            )
        if self.app is None or self.app is not self.learner._sim_app:
            raise RuntimeError("Unexpected simulation application owner")
        return self.learner

    def _release(self):
        if self.learner is None:
            return
        learner, self.learner = self.learner, None
        env = learner.env
        if env.feedback:
            env.feedback.close()
        manager = env._env
        command = manager.command_manager.get_term("ref_motion")
        self.owned = {
            name: weakref.ref(value)
            for name, value in {
                "command": command,
                "manager": manager,
                "scene": manager.scene,
                "context": manager.sim,
                "robot": manager.scene["robot"],
                "platform": manager.scene["platform"],
                **{
                    name: manager.scene.sensors[name]
                    for name in ("contact_forces", "deck_contact_left", "deck_contact_right")
                },
            }.items()
        }
        learner.command_term = learner._aux_contact_sensor = learner._aux_height_scanner = None
        command._link_observation_adapter = None
        for name in ("apply_cache_swap_if_pending_barrier", "_align_dof_to_ref"):
            command.__dict__.pop(name, None)
        command.close()
        manager.close()
        manager.sim.__dict__.pop("step", None)
        if hasattr(manager.sim, "_on_post_physics_ready_callback"):
            manager.sim._on_post_physics_ready_callback = None
        del manager.sim
        learner.env = env._env = learner._sim_app = None


@contextmanager
def simulation():
    session = _Session()
    try:
        yield session
    finally:
        try:
            session._release()
        finally:
            if session.app is not None:
                gc.collect()
                from .shutdown import close_app

                close_app(session.app, getattr(session, "owned", {}))
