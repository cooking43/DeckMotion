"""Recreate the README figure after installing the dataset and H1-2 assets.

Run from the repository root. The two pose strips use horizontally centered
pelvis positions. The H1-2 row renders kinematic references.
"""

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from scipy.spatial.transform import Rotation

from deckmotion.datasets import Corpus

CLIP = "pn3_dynamic_29_s00"
URDF = Path("third_party/HoloMotion/holoretarget/assets/unitree_h1_2/h1_2_handless.urdf")
FRAMES = np.arange(200, 901, 100)
INK = "#173048"
SLATE = "#526b81"
BLUE = "#236cc2"
TEAL = "#008577"
ORANGE = "#d35824"
SCALE = 86  # drawing units per meter, shared between strips

# The viewer looks toward the deck from above its +Y side.
az, el = np.deg2rad([23, 12])
right = np.array([-np.cos(az), np.sin(az), 0])
toward = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
VIEW = Rotation.from_matrix([right, np.cross(toward, right), toward])


def human_poses(session, skeleton, rows, base_from_world):
    """Compose the 59 parent-local rotations and translations in tree order."""
    local = session["pn3_position_cm"][rows] * 0.01
    quats = session["pn3_quat_xyzw"][rows]
    # PN3 Y-up to session Z-up. Center each view on the root in the horizontal plane.
    basis = base_from_world * Rotation.from_matrix([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
    positions = np.zeros_like(local)
    positions[:, 0, 2] = local[:, 0, 1]
    rotations = [basis * Rotation.from_quat(quats[:, 0])]
    for i, parent in enumerate(skeleton["parents"][1:], 1):
        positions[:, i] = positions[:, parent] + rotations[parent].apply(local[:, i])
        rotations.append(rotations[parent] * Rotation.from_quat(quats[:, i]))
    return positions


def robot_poses(clip, base_from_world):
    """Compute H1-2 link transforms for the same frames using URDF joint axes."""
    robot = clip.load_robot()
    names = json.loads(clip.robot_manifest.read_text())["dof_names"]
    angles = dict(zip(names, robot["ref_dof_pos"][FRAMES].T, strict=True))
    description = ElementTree.parse(URDF)
    root = np.zeros((len(FRAMES), 3))
    root[:, 2] = robot["ref_root_pos"][FRAMES, 2]
    transforms = {
        "pelvis": (root, base_from_world * Rotation.from_quat(robot["ref_root_rot"][FRAMES]))
    }
    for joint in description.findall("joint"):
        origin = joint.find("origin")
        offset = np.fromstring(origin.get("xyz"), sep=" ")
        rest = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        spin = Rotation.from_rotvec(angles[joint.get("name")][:, None] * axis)
        point, rot = transforms[joint.find("parent").get("link")]
        transforms[joint.find("child").get("link")] = (point + rot.apply(offset), rot * rest * spin)
    # The pinned handless description has a single, identity-offset visual per link.
    facet = np.dtype([("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])
    for link in description.findall("link"):
        name = link.get("name")
        path = URDF.parent / link.find("visual/geometry/mesh").get("filename")
        yield name, transforms[name], np.fromfile(path, dtype=facet, offset=84)


def render_robot(links, index):
    """Rasterize front-facing STL triangles with orthographic depth testing on CPU."""
    # Supersampled two-meter viewport centered 0.90 m above the floor.
    size = 640
    rgba = np.zeros((size, size, 4), np.uint8)
    depth = np.full((size, size), -np.inf)
    for name, (positions, rotations), mesh in links:
        matrix = (VIEW * rotations[index]).as_matrix().T
        normals = mesh["normal"] @ matrix
        visible = normals[:, 2] > 0
        xyz = mesh["xyz"][visible] @ matrix + VIEW.apply(positions[index])
        xyz[:, :, :2] = (xyz[:, :, :2] + [1, 0.10]) * (size / 2) - 0.5
        # Enumerate only pixels in the projected bounding boxes.
        lo = np.maximum(np.ceil(xyz[:, :, :2].min(axis=1)).astype(int), 0)
        hi = np.minimum(np.floor(xyz[:, :, :2].max(axis=1)).astype(int), size - 1)
        width, height = np.maximum(hi - lo + 1, 0).T
        counts = width * height
        face = np.repeat(np.arange(len(counts)), counts)
        offset = np.arange(len(face)) - np.repeat(np.cumsum(counts) - counts, counts)
        x = lo[face, 0] + offset % width[face]
        y = lo[face, 1] + offset // width[face]
        # Barycentric weights interpolate camera depth at each pixel center.
        a, b, c = xyz[face].transpose(1, 2, 0)
        u, v = b - a, c - a
        determinant = u[0] * v[1] - v[0] * u[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            s = ((x - a[0]) * v[1] - (y - a[1]) * v[0]) / determinant
            t = (u[0] * (y - a[1]) - u[1] * (x - a[0])) / determinant
        inside = (s >= 0) & (t >= 0) & (s + t <= 1)
        z = a[2, inside] + s[inside] * u[2, inside] + t[inside] * v[2, inside]
        x, y, face = x[inside], y[inside], face[inside]
        np.maximum.at(depth, (y, x), z)
        keep = z == depth[y, x]
        light = np.clip(normals[visible][face[keep]] @ [-0.40, 0.68, 0.61], 0, 1)
        shade = np.array([21, 38, 56]) + light[:, None] * [91, 118, 132]
        if "shoulder_roll" in name or "hip_pitch" in name:
            shade = np.array([9, 54, 66]) + light[:, None] * [23, 129, 108]
        rgba[y[keep], x[keep], :3] = shade
        rgba[y[keep], x[keep], 3] = 255
    return rgba


def draw_human(ax, pose, skeleton, x):
    points = VIEW.apply(pose)[:, :2] * SCALE + [x, 438]
    for i, parent in enumerate(skeleton["parents"][1:], 1):
        name = skeleton["names"][i]
        color = BLUE if name.startswith("Right") else TEAL if name.startswith("Left") else INK
        finger = "Hand" in name and not name.endswith("Hand")
        ax.plot(
            *points[[parent, i]].T, color=color, lw=1.1 if finger else 3.1, solid_capstyle="round"
        )
        if not finger:
            ax.add_patch(
                Circle(points[i], 3.1, facecolor="white", edgecolor=color, lw=1.5, zorder=4)
            )
    head = points[skeleton["names"].index("Head")]
    ax.add_patch(Circle(head + [0, 4], 8.2, color=INK, zorder=5))


def draw_robot(ax, image, angles, x):
    # A small orientation glyph under each pose shows the two-axis deck target.
    deck = Rotation.from_euler("yx", angles[::-1])
    vertices = (VIEW * deck).apply(
        [[-0.6, -0.32, 0], [0.6, -0.32, 0], [0.6, 0.32, 0], [-0.6, 0.32, 0]]
    )
    plane = vertices[:, :2] * SCALE + [x, 248]
    ax.fill(*plane.T, facecolor="#dce7f0", edgecolor="#8ca3b9", lw=1.0)
    ax.plot(*plane[2:].T, color=SLATE, lw=2)
    ax.imshow(
        image,
        origin="lower",
        extent=[x - SCALE, x + SCALE, 248 - 0.10 * SCALE, 248 + 1.90 * SCALE],
        interpolation="bilinear",
        zorder=3,
    )


def overview():
    if not URDF.exists():
        raise FileNotFoundError("Prepare H1-2 assets with scripts/bootstrap_holomotion.py")
    corpus = Corpus("dataset/deckmotion-v1/corpus.json", split="train")
    clip = corpus.by_clip[CLIP]
    platform = clip.load_platform()
    session = corpus.load_session(clip.session_id)
    rows = clip.start_frame + FRAMES
    np.testing.assert_array_equal(session["time_ns"][rows], platform["time_ns"][FRAMES])
    np.testing.assert_array_equal(
        platform["time_ns"][FRAMES] - platform["time_ns"][0], FRAMES * 20_000_000
    )
    if (
        not session["pair_valid"][rows].all()
        or not platform["valid"][FRAMES[0] : FRAMES[-1] + 1].all()
    ):
        raise ValueError("The overview requires complete, paired samples")
    base_from_world = Rotation.from_quat(clip.world_from_base_xyzw).inv()
    humans = human_poses(session, corpus.skeleton, rows, base_from_world)
    links = list(robot_poses(clip, base_from_world))

    width, height = 1430, 625
    fig = Figure(figsize=(width / 100, height / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    xs = np.linspace(235, 1340, len(FRAMES))
    for y in [431, 216]:
        ax.plot([26, width - 26], [y, y], lw=0.9, color="#d8e2eb")
    for i, (x, frame) in enumerate(zip(xs, FRAMES, strict=True)):
        draw_human(ax, humans[i], corpus.skeleton, x)
        draw_robot(ax, render_robot(links, i), platform["gimbal_rad"][frame, 0], x)
        ax.plot([x, x], [63, 209], color="#ccd8e3", lw=1, ls=(0, (3, 3)))
        ax.text(x, 42, f"{frame / 50:g}", ha="center", va="center", size=13, color=INK)
    for y, title, subtitle in [
        (530, "PN3", "59 joints"),
        (325, "H1-2", "Reference"),
        (161, "Deck", "Angle (°)"),
    ]:
        ax.text(32, y, title, weight="bold", size=18, color=INK)
        ax.text(32, y - 27, subtitle, size=13, color=SLATE)
    for value in [-3, 0, 3, 6, 9]:
        y = 103 + value * 10
        ax.text(xs[0] - 22, y, str(value), ha="right", va="center", size=11, color=SLATE)
        ax.plot([xs[0], xs[-1]], [y, y], lw=1.0, color="#aabcce" if value == 0 else "#e8eef4")
    ticks = np.arange(FRAMES[0] * 4, FRAMES[-1] * 4 + 1)
    trace = np.rad2deg(platform["gimbal_rad"][platform["valid"]][ticks])
    for i, (name, color) in enumerate([("Roll", BLUE), ("Pitch", ORANGE)]):
        y = 103 - i * 26
        ax.plot([33, 57], [y, y], lw=2.8, color=color, solid_capstyle="round")
        ax.text(68, y, name, size=12, color=INK, va="center")
        line = 103 + trace[:, i] * 10
        ax.plot(np.linspace(xs[0], xs[-1], len(line)), line, lw=2.5, color=color, zorder=3)
        ax.scatter(
            xs, line[(FRAMES - FRAMES[0]) * 4], s=58, c=color, edgecolor="white", lw=1.3, zorder=4
        )
    ax.text(32, 42, "Clip time (s)", color=INK, size=13, va="center")
    return fig


if __name__ == "__main__":
    overview().savefig("docs/overview.png", dpi=150)
