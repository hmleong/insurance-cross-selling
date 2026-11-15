# Week 4 — RF Float32 / live progress snapshot (2026-11-16 MYT)

Study 2 / RQ3: SHAP explanation stability. This is an experimental validation snapshot, not a final validated release. No retraining, no changes to E/B IDs, additivity tolerance or grouped attribution rules.

## Observed running configuration
- Mode: smoke; evaluation: validation; RF; replicate 1; four treatments.
- E=5000, B=500; threads=2, batch=256.
- Output: `week4_smoke_outputs_rf32_v5` on Google Drive.
- Runner SHA-256: `661178b4eba6ac148f0a369fc2bf7fe86a7e2b3834b5a88112959308de636f99` (exact match to the Colab screenshot).
- Python 3.13.18; numpy 2.4.6; pandas 2.2.3; scikit-learn 1.6.1; imbalanced-learn 0.14.2; xgboost 3.4.1; catboost 1.2.10; shap 0.54.1, as reported in Colab. These are observed versions, not an installation guarantee.

## Evidence and limitations
RF SMOTENC saved prediction reproduction passed to machine precision. Float32 diagnostics passed on 32 observations and 256 randomly selected observations; the latter had max reconstruction error 1.7890430604322605e-06 and runtime 309.52 s. Full 5000-row RF verification remains pending. The observed active run had just started RF baseline batch 1/20. Do not claim the full run succeeded. Thread count does not guarantee TreeSHAP parallelisation. Completed-model checkpoints only. Do not change script bytes, threads, batch size or environment when resuming the same manifest. No concurrent writers to one output directory.

## Usage
Copy these directories into the existing repository on a new branch. Keep existing Week 3 files untouched. Open `notebooks/Capstone2_Week4_SHAP_Stability_rf32_v5.ipynb`, adjust REPO to your checkout, and use the existing Google Drive dataset and Week 3 artifacts. Only execute after the active run ends. Full mode needs genuine protocol approval. The notebook is a reconstructed launcher, not an exact export of the active notebook.

Do not commit datasets, fitted pipelines, customer IDs, raw predictions, logs or output folders. Keep them in controlled persistent storage. SHAP describes model reliance, not causation; Response is interest, not purchase.
