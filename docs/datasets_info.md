# CineBrain setup

BrainBind uses CineBrain, a dataset of synchronized EEG and fMRI recorded while
participants watched naturalistic video. The dataset also provides the video
and text associated with each recording.

Raw data and precomputed features are not stored in this repository. Download
CineBrain from one of the official sources:

- [Project page](https://jianxgao.github.io/CineBrain/)
- [Hugging Face](https://huggingface.co/datasets/Fudan-fMRI/CineBrain)
- [Paper](https://arxiv.org/abs/2503.06940)

## Download

The dataset can be downloaded with the Hugging Face CLI:

```bash
pip install -U "huggingface_hub[cli]"
export CINEBRAIN_DIR=/path/to/CineBrain
hf download Fudan-fMRI/CineBrain \
  --repo-type dataset \
  --local-dir "$CINEBRAIN_DIR"
```

## Directory layout

BrainBind reads `segment_*.json` records and the neural and video feature files
referenced by each record. Omni experiments use `processd_data`; ImageBind
experiments use the feature directory selected in the Hydra configuration.

```text
$CINEBRAIN_DIR/
├── cache/
└── processd_data/
    └── **/segment_*.json
```

The name `processd_data` follows the directory name in the released dataset.

## Configuration

Set the repository and CineBrain roots before training:

```bash
export PROJECT_ROOT=/path/to/Brainbind
export CINEBRAIN_DIR=/path/to/CineBrain
```

These variables are read by
[`configs/paths/default.yaml`](../configs/paths/default.yaml). A different data
location can be passed directly through Hydra:

```bash
python tools/train.py \
  experiment=v1_infonce_cinebrain_eeg_omni \
  data.root1=/path/to/segment_records
```

Check the resolved configuration and generated commands before a full run:

```bash
python tools/train.py --cfg job experiment=v1_infonce_cinebrain_eeg_omni
bash scripts/run_cinebrain_v1.sh --dry-run
```
