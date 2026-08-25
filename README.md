# BrainBind

## Bridging Synchronized EEG and fMRI through Long-Form Naturalistic Video Representations

**Shixiao Wang · Rining Wu · Jian K. Liu**

**British Machine Vision Conference (BMVC), 2026**

BrainBind learns a shared representation for synchronized EEG, fMRI, and
naturalistic video. It maps neural recordings into frozen video embedding
spaces and evaluates the learned alignment through bidirectional retrieval.

The code supports EEG, fMRI, early fusion, and Joint-Dual fusion. It includes
Dual Transformer and S4AE encoders, Omni and ImageBind targets, retrieval
metrics, controlled baselines, and the configurations used in the paper.

## Installation

BrainBind requires Python 3.9 or later. Install a PyTorch build compatible with
your CUDA environment, then install the repository:

```bash
git clone https://github.com/Forainest789/Brainbind.git
cd Brainbind
pip install -e .
```

For development and testing:

```bash
pip install -e ".[dev]"
```

## Data

BrainBind uses the synchronized EEG-fMRI recordings from CineBrain. Raw data,
video features, and checkpoints are not included in this repository.

```bash
export PROJECT_ROOT=/path/to/Brainbind
export CINEBRAIN_DIR=/path/to/CineBrain
```

See [CineBrain setup](docs/datasets_info.md) for download information and the
expected directory layout.

## Training

Train the EEG-to-Omni model with its Hydra configuration:

```bash
python tools/train.py experiment=v1_infonce_cinebrain_eeg_omni
```

The same command pattern applies to the other configurations under
[`configs/experiment/`](configs/experiment/).

## Evaluation

Evaluate a checkpoint with the configuration used for training:

```bash
python tools/test.py \
  experiment=v1_infonce_cinebrain_eeg_omni \
  ckpt_path=/path/to/best_model.pt
```

Evaluation reports bidirectional Recall@K, MRR, mAP, and nDCG. Additional
retrieval controls and embedding analyses are available under [`tools/`](tools/).

## Reproducing the experiments

Preview the full CineBrain matrix without launching any jobs:

```bash
bash scripts/run_cinebrain_v1.sh --dry-run
```

The launcher supports local and Slurm execution, multiple seeds, model and
modality filters, linear and MLP baselines, and chance controls.

List the supplementary ablations and held-out evaluations:

```bash
python tools/run_bmvc_supplementary.py --dry-run
```

For sequential execution on a local multi-GPU machine or Slurm cluster:

```bash
bash scripts/launch_all_a100_sequential.sh --dry-run
```

## Repository layout

```text
configs/   Data, model, trainer, and experiment configurations
scripts/   Experiment launchers
src/       Data modules, neural encoders, losses, and metrics
tests/     Configuration and regression checks
tools/     Training, evaluation, preprocessing, and analysis programs
```

## Verification

```bash
python -m pytest -q
python -m compileall -q src tools
```

## Citation

```bibtex
@inproceedings{wang2026brainbind,
  title     = {BrainBind: Bridging Synchronized EEG and fMRI through Long-Form Naturalistic Video Representations},
  author    = {Wang, Shixiao and Wu, Rining and Liu, Jian K.},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2026}
}
```

## License

BrainBind is released under the [MIT License](LICENSE).
