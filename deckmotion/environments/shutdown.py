"""Finish one headless simulation in its own process.

Isaac Sim 5.0 can retain PhysX handles via finished constructor frames and
SDK caches. Limit cleanup to the tested SDK sources and owned references.
Other builds take the standard application close path.
"""

import gc
import hashlib
import inspect
import types
from pathlib import Path


def clear_owned_finished_frames(owned_weakrefs, allowlist):
    if not owned_weakrefs or not allowlist:
        raise ValueError("Explicit owned objects and a reviewed allowlist are required")
    if any(not path.startswith("/") or not function for path, function in allowlist):
        raise ValueError("Allowed frame paths must be absolute")
    cleared = []
    seen = set()
    for name, ref in owned_weakrefs.items():
        obj = ref()
        if obj is None:
            continue
        for frame in gc.get_referrers(obj):
            if not isinstance(frame, types.FrameType) or id(frame) in seen:
                continue
            key = (frame.f_code.co_filename, frame.f_code.co_name)
            if key not in allowlist:
                continue
            locals_snapshot = frame.f_locals
            if not any(value is obj for value in locals_snapshot.values()):
                continue
            seen.add(id(frame))
            frame.clear()
            locals_snapshot.clear()
            cleared.append({"owned_object": name, "file": key[0], "function": key[1]})
        del obj
    gc.collect()
    return cleared


def close_app(app, refs):
    """Clear reviewed completed frames and close the application.

    The caller must first drop its strong reference to the completed algorithm.
    The SDK return and the operating-system child exit remain distinct checks.
    """
    import carb
    import omni.ui as ui  # noqa: PLR0402
    from isaaclab.sim import SimulationContext as Context
    from isaacsim.core.simulation_manager import SimulationManager as Manager
    from isaacsim.core.simulation_manager.impl.extension import Extension

    sources = (
        (Manager, "8802f455e5c0ee71c7a230b68d4a32adc55029254a717744471a7d0852d8585f"),
        (Extension, "97d57888c3e8f6dc871b7ef09560069bd3195fbbf7e5fb90b05a4d6c07a50abd"),
    )
    for owner, expected in sources:
        source = Path(inspect.getsourcefile(owner))
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            return app.close(wait_for_replicator=False)
    if (
        app.config.get("fast_shutdown") is not False
        or carb.settings.get_settings().get("/app/fastShutdown") is not False
    ):
        raise ValueError("SDK and Kit must both use normal shutdown")

    if not refs:
        return app.close(wait_for_replicator=False)
    gc.collect()
    from holomotion.src.algo import ppo_tf
    from isaaclab.envs import manager_based_env

    lab = str(Path(manager_based_env.__file__).resolve().parents[1]) + "/"
    holo = str(Path(ppo_tf.__file__).resolve().parents[1]) + "/"
    dyn = str(Path(__file__).resolve().parent) + "/"
    allowlist = {
        (holo + "algo/ppo_tf.py", "_setup_data_buffers"),
        (holo + "env/mode_masked_motion_tracking.py", "_init_isaaclab_env"),
        (holo + "env/motion_tracking.py", "__init__"),
        (holo + "env/isaaclab_components/isaaclab_motion_tracking_command.py", "__init__"),
        (holo + "env/isaaclab_components/isaaclab_motion_tracking_command.py", "_init_motion_lib"),
        (dyn + "paired.py", "__init__"),
        (dyn + "paired.py", "_init_isaaclab_env"),
        (lab + "assets/asset_base.py", "__init__"),
        (lab + "assets/articulation/articulation.py", "__init__"),
        (lab + "sensors/contact_sensor/contact_sensor.py", "__init__"),
        (lab + "scene/interactive_scene.py", "__init__"),
        (lab + "scene/interactive_scene.py", "_add_entities_from_cfg"),
        (lab + "managers/command_manager.py", "__init__"),
        (lab + "managers/command_manager.py", "_prepare_terms"),
        (lab + "managers/manager_base.py", "__init__"),
        (lab + "envs/manager_based_env.py", "__init__"),
        (lab + "envs/manager_based_rl_env.py", "__init__"),
        (lab + "envs/manager_based_rl_env.py", "load_managers"),
    }
    clear_owned_finished_frames(refs, allowlist)
    ctx = Context.instance()
    if ctx is not None:
        handle = ctx._app_control_on_stop_handle
        if handle is not None:
            handle.unsubscribe()
            ctx._app_control_on_stop_handle = None
        ctx.stop()
        if (
            Manager.get_physics_sim_view() is not None
            or Manager._physics_sim_view__warp is not None
        ):
            raise RuntimeError("PhysX views remain after stop")
        Context.clear_instance()
        del ctx, handle
    original_shutdown = Extension.on_shutdown

    def clean_extension(self):
        original_shutdown(self)
        for name in (
            "_timeline",
            "_message_bus",
            "_physx_sim_interface",
            "_physx_interface",
            "_carb_settings",
            "_simulation_manager_interface",
        ):
            setattr(Manager, name, None)
        gc.collect()

    Extension.on_shutdown = clean_extension
    import omni.physx as physx_module
    from omni.physx.scripts.extension import PhysxExtension

    old_physx_shutdown = PhysxExtension.on_shutdown
    names = (
        "get_physx_statistics_interface",
        "get_physx_stage_update_interface",
        "get_physx_attachment_private_interface",
        "get_physx_benchmarks_interface",
        "get_physx_simulation_interface",
        "get_physx_cooking_interface",
        "get_physx_cooking_private_interface",
        "get_physx_scene_query_interface",
        "get_physx_visualization_interface",
        "get_physxunittests_interface",
        "get_physx_property_query_interface",
        "get_physx_interface",
    )

    def clean_physx_shutdown(self):
        for name in names:
            getter = getattr(physx_module, name)
            if hasattr(getter, "iface"):
                del getter.iface
        old_physx_shutdown(self)

    PhysxExtension.on_shutdown = clean_physx_shutdown
    for title in list(ui.Workspace.get_show_window_titles()):
        ui.Workspace.set_show_window_fn(title, None)
    gc.collect()
    try:
        app.close(wait_for_replicator=False)
    finally:
        PhysxExtension.on_shutdown = old_physx_shutdown
        Extension.on_shutdown = original_shutdown
