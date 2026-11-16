# Predicting Insurance Cross-Sell Response Using Explainable Machine Learning

## Ranking Utility and SHAP Explanation Stability

**Programme:** Master of Data Science, Sunway University  
**Module:** MRP5025 — Capstone Project 2  
**Research Status:** Experimental implementation and validation in progress

---

## 1. Project Overview

This research investigates the application of explainable machine learning to insurance cross-sell response prediction using an imbalanced customer dataset.

The study extends conventional predictive performance evaluation by examining whether feature explanations remain consistent across repeated model retraining.

The research focuses on three dimensions:

- Predictive ranking utility
- Effects of class imbalance treatments
- SHAP explanation stability

## 2. Research Questions

| Research Question | Research Focus |
|---|---|
| RQ1 | How do selected machine-learning models compare in predictive ranking utility? |
| RQ2 | How do different class imbalance treatments affect predictive ranking performance and probability prediction accuracy? |
| RQ3 | How stable are SHAP feature explanations across retraining replicates, and how does explanation stability relate to predictive ranking performance? |

## 3. Research Design

The research comprises two sequential and interconnected studies using the same dataset, fixed data partitions and a consistent experimental framework.

| Study | Research Question | Experimental Focus |
|---|---|---|
| Study 1 — Model Comparison | RQ1 | Predictive ranking performance across four machine-learning algorithms |
| Study 1 — Imbalance Analysis | RQ2 | Effects of four imbalance treatment conditions |
| Study 2 — Explanation Stability | RQ3 | SHAP feature attribution consistency across repeated retraining |
| Integrated Analysis | RQ1–RQ3 | Relationship between predictive utility and explanation stability |

Study 2 reuses the fitted models generated in Study 1 rather than independently retraining a new set of models.

## 4. Dataset

The study uses the [Kaggle Health Insurance Cross-Sell Prediction Dataset](https://www.kaggle.com/datasets/anmolkumar/health-insurance-cross-sell-prediction).

| Dataset Characteristic | Description |
|---|---|
| Observations | 381,109 |
| Predictor variables | 10 |
| Target variable | Response |
| Positive response rate | Approximately 12.26% |
| Training partition | 60% |
| Validation partition | 20% |
| Testing partition | 20% |

The target represents customer interest in vehicle insurance rather than confirmed insurance purchases.

## 5. Experimental Configuration

### Machine-Learning Models

- Logistic Regression (LR)
- Random Forest (RF)
- XGBoost (XGB)
- CatBoost

### Class Imbalance Treatments

- Baseline — no imbalance treatment
- Class weighting
- Random undersampling (RUS)
- SMOTENC

### Repeated Retraining Framework

| Component | Configuration |
|---|---:|
| Machine-learning algorithms | 4 |
| Imbalance treatments | 4 |
| Model-treatment configurations | 16 |
| Retraining replicates | 30 |
| Planned full model fits | 480 |
| Training subsample per replicate | 50% of training partition |
| SHAP explanation observations | 5,000 |
| SHAP background observations | 500 |
| Planned pairwise stability comparisons | 6,960 |

All model-treatment configurations use paired training subsamples within each replicate to support fair comparison.

## 6. Evaluation Metrics

### Study 1 — Predictive Ranking Utility

| Metric | Purpose |
|---|---|
| Average Precision (AP) | Primary ranking performance metric |
| PR-AUC | Precision-recall performance |
| ROC-AUC | Classification discrimination |
| Precision@10% | Positive response rate among top-ranked customers |
| Recall@10% | Proportion of positive responses captured |
| Lift@10% | Ranking utility relative to random selection |
| Brier Score | Probability prediction error |
| Calibration diagnostics | Probability reliability |
| Runtime | Computational efficiency |

### Study 2 — Explanation Stability

| Metric | Purpose |
|---|---|
| Top-3 Jaccard similarity | Agreement of leading features |
| Top-1 agreement | Consistency of the most important feature |
| Kendall's tau-b | Pairwise feature ranking agreement |
| Kendall's W | Overall ranking concordance |
| Direction consistency | Stability of SHAP contribution signs |
| Feature rank standard deviation | Variability of feature rankings |

Cramér's V is used as a supporting diagnostic to investigate categorical feature associations and their potential relationship with explanation instability.

## 7. Research Implementation Workflow

| Week | Activity | Research Output |
|---|---|---|
| Week 1 | Dataset audit, EDA and baseline pilot | Validated dataset and initial model comparison |
| Week 2 | Model tuning and imbalance treatments | Preliminary comparison of 16 configurations |
| Week 3 | Full repeated retraining experiments | Predictive performance and saved pipelines |
| Week 4 | SHAP explanation stability | Feature attributions and stability metrics |
| Week 5 | Integrated analysis | Performance–stability trade-offs |
| Week 6 | Report preparation | Results, discussion and research conclusions |
| Week 7 | Final review and submission | Completed capstone report |

## 8. Repository Structure

```text
insurance-cross-selling/
├── notebooks/
│   ├── 01_Week1_EDA_Pilot.ipynb
│   ├── 02_Week2_Model_Tuning_Imbalance.ipynb
│   ├── 03_Week3_Full_Experiments.ipynb
│   ├── 04_Week4_SHAP_Stability.ipynb
│   ├── 04b_Week4_SHAP_Model_Progress.ipynb
│   ├── 04c_Week4_SHAP_RF32_V5.ipynb
│   └── 05_Week5_Integrated_Analysis.ipynb
├── src/
│   ├── week3/
│   ├── week4_original/
│   ├── week4_model_progress/
│   └── week4_rf32_v5/
├── docs/
├── .gitignore
├── requirements.txt
└── README.md
```

## 9. Implementation Notebooks

| Notebook | Description |
|---|---|
| [Week 1 — EDA and Pilot](notebooks/01_Week1_EDA_Pilot.ipynb) | Dataset validation and baseline experiments |
| [Week 2 — Model Tuning](notebooks/02_Week2_Model_Tuning_Imbalance.ipynb) | Hyperparameter tuning and imbalance treatment comparison |
| [Week 3 — Full Experiments](notebooks/03_Week3_Full_Experiments.ipynb) | Full 480-fit experimental framework |
| [Week 4 — Original SHAP](notebooks/04_Week4_SHAP_Stability.ipynb) | Original explanation stability implementation |
| [Week 4b — Model Progress](notebooks/04b_Week4_SHAP_Model_Progress.ipynb) | Individual model selection and live batch progress |
| [Week 4c — RF32 V5](notebooks/04c_Week4_SHAP_RF32_V5.ipynb) | Random Forest Float32 numerical correction |
| [Week 5 — Integrated Analysis](notebooks/05_Week5_Integrated_Analysis.ipynb) | Consolidated research results and trade-off analysis |

## 10. Source-Code Version History

| Version | Description |
|---|---|
| [Week 3](src/week3/) | Model development, repeated retraining and performance evaluation |
| [Week 4 Original](src/week4_original/) | Initial SHAP explanation stability implementation |
| [Week 4 Model Progress](src/week4_model_progress/) | Model selection and live progress reporting |
| [Week 4 RF32 V5](src/week4_rf32_v5/) | Random Forest Float32 input conversion and numerical verification |

Previous implementations are retained to support experimental traceability and reproducibility.

## 11. Current Research Progress

- [x] Dataset audit and exploratory data analysis
- [x] Preliminary model comparison
- [x] Imbalance treatment pilot
- [x] Full retraining implementation
- [x] SHAP explanation stability implementation
- [x] Random Forest prediction reproduction verification
- [x] 32-observation SHAP numerical diagnostic
- [x] 256-observation SHAP numerical diagnostic
- [ ] Full-sample SHAP numerical verification
- [ ] Complete SHAP stability analysis
- [ ] Integrated research findings
- [ ] Final research report

The Random Forest Float32 implementation has passed preliminary numerical diagnostics on 32 and 256 explanation observations. Full-sample verification remains in progress.

## 12. Reproducibility

The experimental framework incorporates:

- Fixed stratified training, validation and testing partitions
- Recorded random seeds and paired training subsamples
- Training-only preprocessing and imbalance treatments
- Saved fitted model pipelines
- Fixed SHAP explanation and background samples
- SHA-256 source and artifact verification
- SHAP prediction reconstruction checks
- Model-level checkpointing
- Experimental runtime logging

The recorded Python dependencies are available in [requirements.txt](requirements.txt).

Additional methodology and validation documentation is available in [docs/](docs/).

Datasets, fitted models and detailed experimental outputs are maintained separately from the source-code repository.

## 13. Research Limitations

SHAP feature attributions describe model reliance and should not be interpreted as causal relationships.

Predictive ranking performance on a public benchmark dataset does not establish real-world insurance conversion rates or commercial uplift.

Repeated retraining results and pairwise stability comparisons are statistically dependent and require appropriate interpretation.

Computational feasibility and full-sample explanation accuracy remain important considerations for the final experimental evaluation.

## 14. Academic Purpose

This repository supports the implementation, validation and documentation of the Master of Data Science Capstone Project 2 research at Sunway University.

The research remains under development. Preliminary findings should not be interpreted as final research conclusions.
