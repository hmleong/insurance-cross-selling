# Capstone Project 2 Documentation

This directory contains supporting documentation for the MRP5025 Data Science Capstone Project 2 at Sunway University. See the [project README](../README.md) for the research objectives, experimental design, notebook links and key findings.

## Final Evaluation

The final analysis covered 16 classifier–treatment configurations, with 30 matched refits per configuration. It included 480 predictive fits and 480 corresponding sets of SHAP attributions. The explanation analysis used a fixed cohort of 5,000 held-out customers.

The final Random Forest explanations used original-feature Permutation SHAP. The [Week 5 integration notebook](../notebooks/05_Week5_Integrated_Analysis.ipynb) brings together the predictive and explanation stability results.

## Historical Documentation

The [Week 4 Float32 diagnostic note](week4_rf32_v5.md) records an earlier Random Forest investigation. Its smoke-test findings apply to that snapshot. The accompanying checksum manifests document the original archived files and their paths.

## Reproducing the Analysis

Start with the notebook sequence in the [project README](../README.md) and consult the [Python dependencies](../requirements.txt). The workflow uses fixed data partitions and matches training subsamples across configurations within each refit. Generated datasets, customer-level outputs and fitted models are maintained separately from the source code.
