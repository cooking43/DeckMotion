"""Equal-session reduction for one actor and one fixed test command."""

from collections import defaultdict

import numpy as np

from .metrics import load_trajectory, score


def _averages(reports):
    # A clip's rate counts once within its session, regardless of duration.
    return {
        key: float(np.mean([r[key] for r in reports]))
        for key in reports[0]
        if key not in ("states", "actions") and not key.startswith("first_")
    }


def aggregate(traces, expected):
    identity = None
    clips = {}
    sessions = defaultdict(list)
    for trace in traces:
        clip = str(trace["clip"])
        source = expected.get(clip)
        if (
            source is None
            or clip in clips
            or str(trace["split"]) != "test"
            or source.session_id != str(trace["session"])
            or source.length != int(trace["source_frames"])
        ):
            raise ValueError(f"Unexpected, duplicate or mismatched test clip {clip}")
        current = {k: str(trace[k]) for k in ("actor_sha256", "leg", "role", "mode")}
        current["seed"] = int(trace["seed"])
        if identity is not None and current != identity:
            raise ValueError("Use one model, seed, leg condition and command per aggregate")
        identity = current
        clips[clip] = score(trace)
        sessions[source.session_id].append(clip)
    if not expected or set(clips) != set(expected):
        raise ValueError(f"Incomplete test coverage. Missing {sorted(set(expected) - set(clips))}")
    result = {"model": identity, "clips": clips}
    for span in ("real_input", "full_clip"):
        means = {
            session: _averages([clips[c][span] for c in keys]) for session, keys in sessions.items()
        }
        result[span] = {
            "sessions": means,
            "session_balanced_mean": _averages(list(means.values())),
            "height_violations": sum(
                r[span]["first_height_violation_frame"] is not None for r in clips.values()
            ),
            "clips_with_termination": sum(
                r[span]["first_termination_frame"] is not None for r in clips.values()
            ),
        }
    # Equation (21) pools full-clip frames within each session. This differs
    # from the equal-clip reduction above when session clips have unequal lengths.
    distances = {}
    for session, keys in sessions.items():
        spans = [clips[key]["full_clip"] for key in keys]
        distances[session] = (
            1000
            * sum(s["world_xy_m"] * s["states"] for s in spans)
            / sum(s["states"] for s in spans)
        )
    result["paper_horizontal_by_session_mm"] = distances
    result["paper_horizontal_mm"] = float(np.mean(list(distances.values())))
    result["height_pass_pct"] = (
        100 * (len(clips) - result["full_clip"]["height_violations"]) / len(clips)
    )
    return result


def aggregate_files(paths, corpus):
    from deckmotion.datasets import Corpus

    expected = Corpus(corpus, split="test").by_clip
    return aggregate((load_trajectory(path) for path in paths), expected)
