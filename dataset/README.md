# DeckMotion recordings

The [v1.0.0 release](https://github.com/cooking43/DeckMotion/releases/tag/v1.0.0) provides 43 paired PN3 and H30 recordings under [CC BY-NC 4.0](LICENSE). The data stay outside Git. Follow the [initial setup](../README.md#start-with-the-data) in a Python 3.11 environment. Run these commands from the repository root.

```bash
python -m pip install -e .
python scripts/download_dataset.py
```

Add `--raw` to include the native-rate numerical streams. For an offline installation, supply `--from-dir` with the directory holding the downloaded ZIP files.

| Archive | Contents |
| --- | --- |
| [deckmotion-v1.zip](https://github.com/cooking43/DeckMotion/releases/download/v1.0.0/deckmotion-v1.zip) | 50 Hz aligned PN3 and H30, 72 H1-2 clips, 200 Hz platform targets, masks and split |
| [deckmotion-raw-v1.zip](https://github.com/cooking43/DeckMotion/releases/download/v1.0.0/deckmotion-raw-v1.zip) | Native-rate measurements with relative timestamps and counters |

Read the [format and coordinate conventions](../docs/data.md) before indexing the data. The published split is disjoint by session. It uses 39 sessions for training and four for testing.

## Read a paired clip

Only NumPy and h5py are needed for this example.

```python
from deckmotion.datasets import Corpus

dataset = Corpus("dataset/deckmotion-v1/corpus.json", split="test")
clip = next(iter(dataset.by_clip.values()))
session = dataset.load_session(clip.session_id)
rows = slice(clip.start_frame, clip.start_frame + clip.length)
robot = clip.load_robot()
platform = clip.load_platform()
assert session["pair_valid"][rows].all()
assert (session["time_ns"][rows] == platform["time_ns"]).all()
print(clip.clip_key, robot["ref_dof_pos"].shape)
print(platform["gimbal_rad"][platform["valid"]].shape)
```

With the training dependencies installed, use `from deckmotion.datasets.training import PairedHdf5Dataset`. Pass `split="train"` to reproduce the 229 overlapping training windows. For full clips, pass `max_frame_length=10000`. Call `close()` when finished.

## Check an installation

```bash
python -m deckmotion.datasets.check
python -m deckmotion.datasets.check --raw
```

The first command verifies file digests, aligned records, robot clips, platform projections and training windows. The second also reconstructs the aligned measurements from the optional native-rate data. These CPU checks do not require a simulator.
