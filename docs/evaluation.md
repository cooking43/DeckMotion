# Evaluate DeckMotion

Run the commands below from the repository root after [setup](../README.md). Use a new output path each time. The [dataset](data.md) and policy bundles are separate downloads.

| Task | Required inputs and runtime |
| --- | --- |
| Plot a reference | Paired dataset and the base Python dependencies |
| Test the actor | Actor bundle, patched HoloMotion and policy dependencies on CPU |
| Check a simulation configuration | Actor bundle, paired dataset, patched HoloMotion and policy dependencies |
| Record a closed-loop trial | The same inputs plus the [Isaac Lab training environment](training.md) and one CUDA device |
| Score or plot a recording | A completed trajectory and the base Python dependencies |
| Aggregate a command | All seven test trajectories plus the paired dataset index and files |

## Inspect a reference

```bash
python scripts/visualize.py --clip pn3_dynamic_9_s02 --output tmp/motion.png
```

The figure shows the reference pelvis path, height and horizontal speed in the session frame, alongside the valid 200 Hz roll and pitch targets. To inspect training data, add `--split train` and select a training clip such as `pn3_XY_3_s00`. The default corpus is `dataset/deckmotion-v1/corpus.json`. Use `--corpus` for another extraction location.

## Test the policy on CPU

```bash
export PYTHONPATH="$PWD:$PWD/third_party/HoloMotion"
OMP_NUM_THREADS=1 python scripts/evaluate.py infer \
  --model models/full_leg/student --smoke-test --output tmp/actions.npy
```

This command checks the SHA-256 in `actor.json`, strictly loads `model.safetensors` including observation normalization, and runs two zero inputs. The result is a finite float32 array of shape `[2, 27]`. Synthetic inputs exercise the model interface only. You can also use `models/no_leg/student` or a locally trained student directory such as `runs/student/model_511/actor`. Teacher bundles require additional privileged simulator features and are excluded from these commands.

## Record a simulation

First run a CPU preflight. It resolves the actor schema, command, split and clip, checks the bundle digest, and constructs a single padded H1-2 reference. It leaves the output directory uncreated.

```bash
python scripts/evaluate.py simulate --dry-run --model models/full_leg/student \
  --clip pn3_dynamic_9_s02 --output tmp/rollout
```

For this clip the preflight reports 1,006 source frames and 1,011 frames including the future-only padding. In the Isaac Lab environment, run the same command without `--dry-run` to record one headless simulation.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py simulate \
  --model models/full_leg/student --clip pn3_dynamic_9_s02 \
  --mode WholeBody-14 --output tmp/rollout
```

The full-leg condition defaults to `WholeBody-14`. It also accepts `Pelvis-1`, `Keypoint-3`, `Keypoint-5`, `UpperBody-6` and `UpperBody-Mobile-7`. The no-leg condition uses only `UpperBody-Mobile-7` with nominal initial leg positions and zero leg velocities. Both policies control all 27 joints. `UpperBody-6` excludes the pelvis, so its position correction is masked. See the [exact link sets](../configs/environment/scene.yaml) and [feedback implementation](../deckmotion/environments/feedback.py).

The evaluator uses a single cache window, disables training randomization, and starts at the first observed frame. At each 50 Hz control step, the platform executes the matching four 200 Hz targets. The student sees the current world-horizontal reference-minus-robot pelvis displacement expressed in the measured robot frame, added to eligible preview error slots. The actor receives no privileged contact labels.

The [simulation loop](../deckmotion/evaluation/simulator.py) retains the raw termination and timeout flags. It suppresses physical resets and policy history resets so the recording continues after a failure. This relies on Isaac Lab's `ManagerBasedRLEnv.step` computing termination before reward, then resetting and advancing commands. It checks the reference frame, window, cache generation and platform step count throughout the clip. Require a zero process exit and a complete `metrics.json` before using a recording.

### Inspect the recording

```bash
python scripts/evaluate.py score --trajectory tmp/rollout/trajectory.npz
python scripts/visualize.py --trajectory tmp/rollout/trajectory.npz --output tmp/tracking.png
OMP_NUM_THREADS=1 python scripts/evaluate.py infer --model models/full_leg/student \
  --observations tmp/rollout/observations.npy --output tmp/replay.npy
```

The plot compares the simulated and reference paths in the normalized simulation frame. The dashed height line marks 0.25 m. The shaded tail marks inputs that use held preview poses.

`observations.npy` stores one contiguous float32 sequence of shape `[N-1, 1372]` before normalization. Inference restores the model's statistics, starts an empty transformer cache and processes rows chronologically. Never concatenate episodes. The first 107 values contain proprioception, reference height and masks. The remaining 1,265 values contain target positions, position errors, target rotations, rotation errors and time offsets in that order. Each term is flattened over all five future frames before concatenation. Inputs already contain any position correction. Raw joint angles or a motion file alone cannot replace these observations.

CPU replay produces the deterministic, unscaled actor outputs for those fixed inputs. It does not advance physics. To inspect numerical differences from the recorded actions, run

```bash
python - <<'PY'
import numpy as np

replayed = np.load("tmp/replay.npy", allow_pickle=False)
with np.load("tmp/rollout/trajectory.npz", allow_pickle=False) as trace:
    recorded = trace["actions"]
assert replayed.shape == recorded.shape
print("Maximum absolute action difference", np.max(np.abs(replayed - recorded)))
PY
```

## Scoring protocol

For a clip of N source frames, `trajectory.npz` contains the initial state and N−1 post-action states. Its `reference_frame` runs from zero to N−1, with `time_s` spaced at 20 ms. The `robot_body_world` and `reference_body_world` arrays hold 28 XYZ positions in meters per state. The corresponding `robot_joint_pos` and `reference_joint_pos` hold 27 angles in radians. Both use the included URDF names. `deck_xyz_xyzw` contains the simulated deck position and unit quaternion. The arrays `actions`, `terminated`, `truncated` and `synthetic_future_count` each have N−1 rows. Flags at index i belong to state i+1.

The actor requests reference offsets 1 through 5. The cache holds the final pose with zero velocities for five extra frames and marks padded platform samples invalid. Physics stops at the last real state. Only the final four actions use synthetic previews. Both scoring spans retain states after failures.

| JSON key | Scored states | Actions |
| --- | ---: | ---: |
| `real_input` | N−4 | N−5 |
| `full_clip` | N | N−1 |

The [scorer](../deckmotion/evaluation/metrics.py) reports mean Euclidean distances between corresponding links in millimeters for all 28 bodies, the commanded subset and the six upper-body links. `world_xy_m` averages horizontal pelvis distances in the world frame. Deck-plane error rotates the full 3D pelvis difference into the simulated deck frame before measuring its horizontal norm. Joint MAE uses absolute angular differences for all joints, the 12 leg joints or the 14 arm joints. Root velocity error uses differences of consecutive pelvis displacements. The two 14-point diagnostics exclude the initial state and use hip and shoulder **yaw** links. XY alignment subtracts the current pelvis XY difference while preserving height and heading.

A height violation means an absolute world-frame pelvis height difference strictly above 0.25 m. Each first-event frame is zero-based or null if absent. A completed recording can include a fall. These tracking metrics alone do not establish a task success rate.

## Aggregate all test clips

The following Bash example runs one model and one command. Run each clip in a separate process and stop the loop on failure.

```bash
set -e
for clip in pn3_dynamic_{3_s00,5_s00,5_s01,9_s00,9_s01,9_s02,24_s00}
do
  CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py simulate \
    --model models/full_leg/student --mode WholeBody-14 \
    --clip "$clip" --output "runs/test/$clip"
done
python scripts/evaluate.py aggregate --trajectories runs/test/*/trajectory.npz \
  --output runs/summary.json
```

The [aggregate](../deckmotion/evaluation/aggregate.py) checks clip coverage, session identity, source lengths, actor digest, role, seed and command. The paper uses three separate reductions.

- **Motion tracking (Eq. 20)** uses `real_input.session_balanced_mean`. It averages frames within a clip, clips within a session, then the four sessions equally.
- **Horizontal pelvis error (Eq. 21)** uses `paper_horizontal_mm`. Compute the world XY distance at each state, including the initial state and all four states reached with held previews. Pool the distances of **all frames** within each session and average them. Convert the four resulting distances to millimeters and average them equally. The per-session values are in `paper_horizontal_by_session_mm`. Sessions contain 1,500, 1,490, 1,494 and 1,500 frames. The `world_xy_m` fields in the tracking summaries use equal clip weights and can therefore differ.
- **Height passing percentage** uses `height_pass_pct`, the fraction of complete clips with no height violation multiplied by 100. First-event frames stay in the clip records.

For a full-leg multi-seed comparison, average the six command results and the repeated seeds equally. The no-leg condition has one command. One released seed cannot reproduce a multi-seed estimate.

## Release checks

Both packaged students completed closed-loop Isaac Lab runs on training clip
`pn3_Y_3_s01`. The full-body student used `WholeBody-14` and the upper-body
specialist used `UpperBody-Mobile-7`. Each run returned exit code zero and
saved 51 actions and 52 states. Replaying each set of saved observations
on a single CPU thread gave a maximum absolute action difference of less
than 1.44 × 10⁻⁶ compared with the recorded GPU actions.

The public scorer was also checked against 147 existing student recordings
from the research runs, covering three seeds, seven clips and seven
condition-command pairs. This verifies offline scoring on those recordings.
Only one seed's policies are included in this release.
