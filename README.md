# DeckMotion

**Humanoid motion tracking on dynamic support surfaces**

[Dataset](dataset/README.md) · [Policy weights](https://github.com/cooking43/DeckMotion/releases/tag/v1.0.0) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Results](results/tracking.csv)

DeckMotion pairs human motion with the motion of the platform underfoot. A Unitree H1-2 policy learns to follow a demonstration while the simulated deck rolls and pitches. A teacher uses deck motion and foot contact forces during training. The student tracks the reference without a deck IMU or foot-load sensors. It still needs the robot and reference pelvis positions in a shared coordinate frame for directional correction.

![A sequence of captured human poses, corresponding H1-2 references and the deck motion over the same interval](docs/overview.png)

Each column shows the human pose, the H1-2 kinematic target and the deck angles at the same instant of training clip `pn3_dynamic_29_s00`. Both pose sequences are centered horizontally on the pelvis. [Recreate the figure](scripts/plot_overview.py) after installing the paired data and bootstrapping HoloMotion.

## Choose what to download

Git contains the implementation, configuration, tests and DeckMotion student scores. [GitHub Releases](https://github.com/cooking43/DeckMotion/releases/tag/v1.0.0) hosts the archives. Download only the parts you need.

| Resource | Size | Use |
| --- | ---: | --- |
| [Paired dataset](https://github.com/cooking43/DeckMotion/releases/download/v1.0.0/deckmotion-v1.zip) | About 90 MB | Aligned PN3 and H30 measurements, H1-2 references, deck targets and split |
| [Native-rate measurements](https://github.com/cooking43/DeckMotion/releases/download/v1.0.0/deckmotion-raw-v1.zip) | About 47 MB | Reconstruct the alignment from numerical measurements and relative timestamps |
| Student, full-body or upper-body | 1.53 GiB each | Run the actor on saved inputs or in a closed-loop simulation |
| Teacher, full-body or upper-body | 1.53 GiB each | Supply the frozen actor and its privileged residual during student training |

The download scripts verify [archive sizes and SHA-256 digests](assets/releases.json) before extraction. Pass `--from-dir` with a directory containing the same ZIP files for an offline install. Keep about 3.1 GiB free per policy while downloading and unpacking it.

## Start with the data

Use Python 3.11 in a fresh environment and run the examples from the repository root. The editable installation keeps the Python package next to its configuration files and asset index.

```bash
git clone https://github.com/cooking43/DeckMotion.git
cd DeckMotion
python -m pip install -e .
python scripts/download_dataset.py
python -m deckmotion.datasets.check
python scripts/visualize.py --split train --clip pn3_XY_3_s00 --output tmp/reference.png
```

The [data guide](docs/data.md) describes the reference frames, time bases and validity masks. Add `--raw` to the download and check commands to install and verify the native-rate streams. Reading and plotting references requires no simulator.

| Split | Sessions | Clips | H1-2 frames at 50 Hz |
| --- | ---: | ---: | ---: |
| Train | 39 | 65 | 58,168 |
| Test | 4 | 7 | 5,984 |
| Total | 43 | 72 | 64,152 |

One participant performed all motions. The split holds out entire sessions. It tests transfer to unseen recordings of that participant. The paired data use receipt timestamps and assume zero additional inter-stream delay. The two-axis deck targets run at 200 Hz.

## Run a student

[Bootstrap](scripts/bootstrap_holomotion.py) fetches a [pinned HoloMotion checkout](https://github.com/HorizonRobotics/HoloMotion/tree/f52dd81ae935a828b0296f5ee0f833beb7378bf0) under `third_party/`, applies the H1-2 and PPO patches, and checks the Unitree meshes. It leaves existing HoloMotion installations untouched.

```bash
python scripts/bootstrap_holomotion.py
python -m pip install -e '.[policy]'
export PYTHONPATH="$PWD:$PWD/third_party/HoloMotion"
python scripts/download_models.py --leg full_leg --role student
OMP_NUM_THREADS=1 python scripts/evaluate.py infer \
  --model models/full_leg/student --smoke-test --output tmp/actions.npy
```

The CPU check evaluates two synthetic inputs. For the upper-body specialist, select `--leg no_leg` and use `models/no_leg/student`. Both students emit 27 joint actions. The command mask and training objectives differ.

With the [Isaac Lab environment](docs/training.md#simulation-environment) active and the paired data installed, run a short training-set example and rescore its saved states.

```bash
export PYTHONPATH="$PWD:$PWD/third_party/HoloMotion"
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py simulate \
  --model models/full_leg/student --split train --clip pn3_Y_3_s01 \
  --mode WholeBody-14 --output tmp/rollout
python scripts/evaluate.py score --trajectory tmp/rollout/trajectory.npz
python scripts/visualize.py --trajectory tmp/rollout/trajectory.npz --output tmp/tracking.png
```

See [evaluation](docs/evaluation.md) for the seven held-out clips, command masks, terminal states and aggregation rules. To run CPU tests after setup, install `python -m pip install -e '.[policy,test]'` and run `python -m pytest -q`. Tests that need optional resources skip when those resources are missing.

## How the method works

1. **Replay the support surface.** A [paired sampler](deckmotion/datasets/training.py) selects a reference window and its matching deck targets. The [environment](deckmotion/environments/paired.py) advances four physics substeps per control step.
2. **Train a privileged teacher.** A [residual network](deckmotion/algorithms/distillation.py) combines the HoloMotion temporal feature with the deck normal, angular velocity, two foot-load fractions and a validity flag. Its output shifts the mean of the teacher's action distribution.
3. **Distill on student rollouts.** After teacher training, freeze the teacher. The student optimizes [PPO and teacher-to-student KL](deckmotion/algorithms/ppo.py) at the states it visits. It receives no privileged branch at inference.
4. **Encode the direction of the position error.** Both policies use [signed feedback](deckmotion/environments/feedback.py). The horizontal displacement from the robot pelvis to the reference pelvis is expressed in the robot frame and added to the existing pelvis preview errors. This preserves the 1,372-value input shape. The correction is inactive when the command omits the pelvis.

[Training instructions](docs/training.md) cover both stages. Each stage runs 512 PPO updates. The teacher and student train separately, so the teacher adds one training budget. Retraining requires a compatible HoloMotion initialization with an actor and critic. The original initialization is excluded from the release. The published students run independently of it.

## Simulation results

Each row summarizes three training seeds on the four held-out sessions. Full-body rows give equal weight to six commands. Upper-body rows use the seven-link command. Lower errors are better.

| Training condition | Policy | Global MPKPE (mm) | Joint MAE (rad) | Pelvis XY error (mm) |
| --- | --- | ---: | ---: | ---: |
| Full-body | DeckMotion student | **250.62** | **0.17499** | **251.17** |
| Upper-body | DeckMotion student | **173.68** | **0.15545** | **163.47** |

[Per-command results](results/tracking.csv) include errors over the commanded links, arms and legs. The 28-link global metric and 27-joint MAE include the legs even for upper-body commands. The [scoring guide](docs/evaluation.md#scoring-protocol) explains why the tracking and horizontal metrics use different frame ranges. These results describe simulation. The released bundles come from the first of the three training seeds and cannot reproduce the three-seed averages on their own.

## License and attribution

The code uses [Apache-2.0](LICENSE). Both data archives use [CC BY-NC 4.0](dataset/LICENSE). [Third-party notices](NOTICE) cover upstream components. The policy bundles contain research weights learned from a LAFAN1-based initialization and the DeckMotion training split. The software and data licenses do not extend to those weights. No separate redistribution license for the weights is granted here. Upstream assets remain subject to their respective terms.

Please cite [DeckMotion](CITATION.cff) when using this repository or its recordings.

## Acknowledgments and references

We thank [Horizon Robotics](https://github.com/HorizonRobotics/HoloMotion) for HoloMotion and HoloRetarget, and [Unitree Robotics](https://github.com/unitreerobotics/unitree_ros) for the H1-2 description. Our policy initialization was trained on motions from [Ubisoft La Forge's LAFAN1 dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) using the [H1-2 retargeting by lvhaidong](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset). We thank the authors for making these resources available. Please cite the original works when building on them.

```bibtex
@misc{chen2026holomotion1,
  title = {HoloMotion-1 Technical Report},
  author = {Maiyue Chen and Kaihui Wang and Bo Zhang and Xihan Ma and Zhiyuan Yang and Yi Ren and Qijun Huang and Zihao Zhu and Yucheng Wang and Zhizhong Su},
  year = {2026},
  eprint = {2605.15336},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2605.15336}
}

@article{harvey2020robust,
  title = {Robust Motion In-Betweening},
  author = {Félix G. Harvey and Mike Yurick and Derek Nowrouzezahrai and Christopher Pal},
  journal = {ACM Transactions on Graphics},
  volume = {39},
  number = {4},
  year = {2020},
  doi = {10.1145/3386569.3392480}
}

@misc{lvhaidong_lafan1_retargeting,
  title = {{LAFAN1} Retargeting Dataset},
  author = {{lvhaidong}},
  howpublished = {Hugging Face Datasets},
  url = {https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset}
}
```
