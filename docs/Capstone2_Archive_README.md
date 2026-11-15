# Capstone 2 — historical source archive and RF32 V5

MRP5025: Predicting Insurance Cross-Sell Response Using Explainable Machine Learning: Ranking Utility and SHAP Explanation Stability.

## Research workflow

| Stage | Notebook / source | Purpose |
|---|---|---|
| Week 1 | `notebooks/Capstone2_Week1_Pilot.ipynb` | Audit, EDA, fixed split, baseline pilot |
| Week 2 | `notebooks/Capstone2_Week2_Model_Tuning_Imbalance.ipynb` | Validation tuning, 16 configurations, paired pilot |
| Week 3 | `notebooks/Capstone2_Week3_Full_Experiments.ipynb`, `src/week3/` | 30-replicate training, ranking/calibration, saved pipelines |
| Week 4 original | `notebooks/Capstone2_Week4_SHAP_Stability.ipynb`, `src/week4_original/` | Original SHAP and stability implementation |
| Week 4 model progress | `notebooks/Capstone2_Week4_SHAP_Stability_Model_Progress.ipynb`, `src/week4_model_progress/` | Model selection and live batch reporting; reconstructed launcher |
| Week 4 RF32 V5 | `notebooks/Capstone2_Week4_SHAP_Stability_rf32_v5.ipynb`, `src/week4_rf32_v5/` | Exact observed runner with Float32 RF inputs; reconstructed launcher |

## How to use this archive

These are available historical snapshots, not a reconstruction of every chronological edit. The original Week 1–4 notebooks and all archived Python source files are retained byte-for-byte. The two labelled reconstructed launchers are conveniences, not historical notebook exports. The regenerated original Week 4 notebook is byte-identical to the original; the two pairs of Week 4 ZIPs contain identical respective member contents, so no duplicate source trees are needed. Earlier Week 1/2 iterations with the same filenames are not separately recoverable here.

For original Colab launchers, use the corresponding unchanged ZIP in `release_assets/` and upload it under its original filename to `/content`. For V5 follow `docs/week4_rf32_v5.md`. Do not launch another writer into the active output directory. Preserve dataset, versions, frozen protocol and the exact `week3_models.py` bytes required by the saved Week 3 pipelines. Historical snapshots are not all validated for production. The model-progress RF additivity failure and V5 full-sample verification remain unresolved/pending as of the observed run. No actual full experiment is run by creating this archive.

## GitHub import

Create a new branch, e.g. `archive/capstone2-weeks1-4`, from your current repository. Copy files into the existing repository without deleting existing code. Compare any collisions, especially V5 files if already uploaded. Keep the main branch intact until review. Merge the ignore rules in `docs/gitignore_suggested.txt` into your existing `.gitignore`; do not overwrite it blindly. Keep this README under `docs/` so the existing project README is not replaced. Commit source, clean notebooks and documentation only. Do not commit datasets, model binaries, output directories, customer-level IDs or logs. GitHub publication is not performed by this archive.

Verify file hashes from the repository root with `sha256sum -c docs/capstone2_archive.sha256` (or equivalent). Original ZIPs are provided for backward-compatible launchers. Do not alter source files inside a running protocol; a changed source hash or settings requires a separate output protocol.

## Research safeguards

Study 1: RQ1–RQ2 ranking utility and imbalance treatments. Study 2: RQ3 explanation stability using saved models. SHAP is model reliance, not causation. Response represents interest, not purchase. The 32/256-row RF32 diagnostics passed; full 5000-row verification is not established. Preserve the original additivity tolerance. Model-level checkpointing only. Do not claim that the archive represents a successful final experiment.
