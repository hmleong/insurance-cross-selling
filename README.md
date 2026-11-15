# insurance-cross-selling
A machine learning study on insurance cross-selling prediction, focusing on model performance, class imbalance, and SHAP explanation stability.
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
| Lift@10% | Ranking utility relative
