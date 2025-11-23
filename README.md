# WESAD Multimodal Stress Classification

Starter project for multimodal stress-state classification on the WESAD dataset using deep learning and classical baselines.

## Project Structure

- `data/`: raw and processed datasets (raw data not tracked in Git).
- `notebooks/`: exploratory and modelling notebooks.
- `src/`: Python package containing preprocessing, datasets, models, utilities, and training script.
- `configs/`: YAML configuration files.
- `results/`: generated artefacts such as checkpoints, metrics, and plots.

## Getting Started

1. **Install dependencies**
	```bash
	python -m venv .venv
	source .venv/bin/activate
	pip install -r requirements.txt
	```

2. **Place raw WESAD data**
	- Download WESAD and extract each subject folder into `data/raw/<subject_id>/`.

3. **Preprocess data**
	```bash
	python src/data/preprocess.py \
		 --raw_dir data/raw \
		 --processed_dir data/processed \
		 --window_size 60 \
		 --overlap 30 \
		 --target_fs 64 \
		 --train_subjects S2 S3 S4 S5 S6 S7 S8 S9 \
		 --val_subjects S10 \
		 --test_subjects S11
	```
	Update subject splits as needed.

4. **Configure training**
	- Edit `configs/config.yaml` to reflect the number of channels produced during preprocessing and any other hyperparameters.

5. **Train deep learning model**
	```bash
	python src/train.py --config configs/config.yaml
	```

6. **Classical baselines (optional)**
	```bash
	python src/models/classical_baselines.py
	```

## Notes

- The project assumes a 3-class setup (baseline, stress, amusement).
- Checkpoints, metrics, and plots are stored in `results/` with subfolders created automatically.
- Extend the provided modules to add richer augmentations, model variants, or evaluation pipelines.
