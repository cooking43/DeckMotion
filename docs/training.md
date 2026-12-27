# Train on a moving deck

DeckMotion fine-tunes a 27-DOF H1-2 HoloMotion policy in Isaac Lab. The teacher
learns with simulator-only deck and contact features. The student learns from
its own rollouts and a frozen teacher. Both start from the **same initial
HoloMotion actor and critic** with fresh optimizers. The teacher supplies targets
during the second stage.

The original initialization, `model_14500.pt` and its actor and critic, is
**not distributed**. Exact retraining needs those files. A compatible checkpoint
supports a new experiment with different initialization. Released actors are
sufficient for [evaluation](evaluation.md). They lack the critic required for
fine-tuning.

## Simulation environment

Start in the DeckMotion repository root on a Linux machine with Conda, Git
and a compatible NVIDIA GPU. For the CUDA 12.8 stack, use the environment files
from the pinned checkout. The bootstrap downloads the H1-2 meshes. The training
environment additionally needs two upstream submodules. Review the
[upstream environment instructions](https://github.com/HorizonRobotics/HoloMotion/blob/f52dd81ae935a828b0296f5ee0f833beb7378bf0/docs/environment_setup.md)
and the licenses for Isaac Sim and its dependencies before installation.

```bash
python scripts/bootstrap_holomotion.py
(
  set -e
  cd third_party/HoloMotion
  git submodule update --init thirdparties/SMPLSim thirdparties/smplx
  conda env create -f environments/environment_train_isaaclab_cu128.yaml
  conda run -n holomotion_train python -m pip install -r environments/requirements_torch_cu128.txt
  conda run -n holomotion_train python -m pip install -e thirdparties/smplx
)
conda activate holomotion_train
python -m pip install -e '.[policy,test]'
export PYTHONPATH="$PWD:$PWD/third_party/HoloMotion"
python scripts/download_dataset.py
```

The separate PyTorch install follows the upstream version override. Isaac Sim
5.0 declares PyTorch 2.7.0, torchvision 0.22.0 and torchaudio 2.7.0. The tested
environment uses 2.9.1, 0.24.1 and 2.9.1 respectively. Check other dependency
conflicts separately. The dataset already includes the retargeted clips, so
the workflow does not need SMPL body-model files.

## Prerequisites and preflight

Follow the [repository setup](../README.md) for the patched HoloMotion source
and extracted dataset. Use a Python 3.11 training environment with HoloMotion's
dependencies, PyTorch, Isaac Lab 2.2 and Isaac Sim 5.0. Run these commands from
the repository root. Keep the patched checkout first among HoloMotion installs.

```bash
export PYTHONPATH="$PWD:$PWD/third_party/HoloMotion"
python scripts/train.py --role teacher --dry-run --output runs/teacher
python scripts/download_models.py --role teacher --leg full_leg
python scripts/train.py --role student --dry-run --output runs/student \
  --teacher models/full_leg/teacher/actor.json
```

A dry run uses CPU and leaves the output directory uncreated. It checks the PPO
patch, resolves the dataset split, checks joint order, reconstructs the 229
training windows and reports the budget. The student preflight also checks
teacher metadata and hashes. Supply `--checkpoint` to check the presence and
hashes of the three starting files. Without that option, the starting checkpoint
is unchecked. Real training loads both weight files with strict parameter matching.

Place a trusted local initialization in this layout or change the checkpoint path.

```text
models/pretrained/
├── model_14500.pt
└── model_14500/
    ├── actor/model.safetensors
    └── critic/model.safetensors
```

The original starting files have these SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| `model_14500.pt` | `3fb3ac88a669f9b710825ae5b581ac3432c41513953d1cd06cd431025a46094f` |
| Actor | `e3fb34e640f8c3f30af11de10992e81a46da522e1a36fd908eddf697ea2030d1` |
| Critic | `92a20d6a9bbf28b2c134c6822f6a7242f886e41b86169ea510d45606d95391a3` |

## Run one stage at a time

Use one visible CUDA device and a new output directory for each stage. Wait for
a zero process exit and `"status": "closed"` in the teacher's `status.json`
before starting the student. Each process owns one headless simulation.

```bash
export CUDA_VISIBLE_DEVICES=0
initial=models/pretrained/model_14500.pt
python scripts/train.py --role teacher --leg full_leg --seed 20260912 \
  --checkpoint "$initial" --output runs/teacher

python scripts/train.py --role student --leg full_leg --seed 20260912 \
  --checkpoint "$initial" --teacher runs/teacher/model_511.pt --output runs/student
```

To train against a released teacher, substitute
`--teacher models/full_leg/teacher/actor.json` in the student command. Match the
seed and leg condition in that file. A native teacher path resolves to the
adjacent `model_511/actor/actor.json` and the two safetensors files it identifies.

Use `--leg no_leg` for the upper-body condition. It fixes the command mask to
`UpperBody-Mobile-7`, resets 12 leg joints to nominal, removes lower-body tracking
targets from the relevant reward terms and masks knee and ankle targets in the
reference-position loss. The policy still controls all 27 joints and observes
leg proprioception. The full-leg condition samples the six configured command
modes. The three training seeds are 20260912, 20260913 and 20260914.

## What runs

- [PPO](../configs/training/ppo.yaml) runs 512 iterations per stage with
  192 environments and 32 control steps per rollout. Each stage collects
  3,145,728 environment steps. Each update allows three epochs and 24
  minibatches per epoch with native KL early stopping. The actor and critic
  use AdamW and the original adaptive learning-rate settings.
- [H1-2](../configs/robot/h1_2.yaml) uses 300-frame windows with a 50-frame
  minimum, source-adaptive sampling and failure replay. Each selected frame
  drives four 5 ms physics substeps. The deck reset uses the human reference's
  cache row, frame and world normalization. Window boundaries trigger timeouts
  before a future command would be missing.
- The [scene](../configs/environment/scene.yaml) and
  [upper-body overrides](../configs/environment/no_leg.yaml) define rewards,
  terminations, randomization and command masks. The teacher and student share
  these rewards. The student KL enters the policy loss separately.
- `--iterations 2` is useful for a simulator smoke test. The final index is
  zero-based, so a two-iteration teacher produces `model_1.pt`. A smoke test
  cannot establish policy performance.

### Signed pelvis feedback

At each control instant let `d = (ref_x - robot_x, ref_y - robot_y, 0)` in the
shared world frame. Rotate it into the measured pelvis frame with `Rᵀ d`,
using the same proprioceptive orientation estimate as HoloMotion. The local
vertical component can be nonzero on a tilted deck. Add this correction to
each valid pelvis position-error slot at preview offsets 1 through 5, only when
the pelvis is commanded. Target positions and other links stay unchanged.
The [adapter](../deckmotion/environments/feedback.py) applies this once before
feature noise. Teacher, student and student evaluation all use this convention.
The actor still receives 1,372 inputs. Applying the weights to uncorrected
features changes the policy input.

### Privileged teacher and distillation

The [teacher](../deckmotion/algorithms/distillation.py) concatenates its 512
action-head features with the deck normal and angular velocity in the pelvis
frame, two fractions of deck-normal foot load and a validity bit. It adds a
521 → 128 → 27 SiLU residual to the Gaussian mean. The final layer starts at
zero. A separate Adam optimizer uses a learning rate of 1e-6.

Each foot sensor filters contacts to the deck. Normal loads are nonnegative
projections onto the world-space deck normal. Fractions use the sum of both
loads and are zero with a false validity bit at reset or when that sum is at
most 5 N. Runtime checks cover sensor names, filter paths, shapes and reset
timing. Independently check cross-environment contact isolation when changing
the simulator or scene. These signals come from simulated contacts.

The student samples actions without privileged inputs. During the PPO update,
the frozen teacher sees the same student sequences, sampled actions and
attention masks, with observation normalization frozen. For the valid tokens
`V`, the [extra actor loss](../deckmotion/algorithms/ppo.py) is

```text
0.1 / |V| · Σ(t in V) Σ(j=1..27) KL(N_teacher[t,j] || N_student[t,j])
```

Every valid token has equal weight, including times with invalid foot loads.

## Outputs and limits

`config.yaml` records resolved settings. `initial_rewards.json` records active reward
weights, parameters and implementation hashes before the first rollout.
Curriculum weights can change later. Native logs and TensorBoard events stay
in the run directory. `status.json` distinguishes completed updates from a
returned simulator shutdown. The final `model_511.pt` has a sibling directory
containing `actor/` and `critic/`. Use the student `actor/` directory
with the evaluation commands. The teacher also needs `residual.safetensors`.
These compact bundles omit optimizer slots, simulator state and replay state.

CPU tests cover geometry, labels, model loading, gradient isolation and
small synthetic updates. As a release check, the full-body teacher and student
each completed a single PPO update in Isaac Lab with 192 environments and
32 control steps. The student loaded the checkpoint from the preceding
teacher check. Both stages recorded 5,626 valid contact rows out of 6,144,
saved the final weights and exited normally. This checks the training
interface. The original 512-update experiments have not been repeated with
the packaged code. Physical localization, timing and actuator safety are
outside this simulation workflow.
