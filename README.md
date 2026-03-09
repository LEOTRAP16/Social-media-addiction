# Social Media Addiction Classifier

> Binary classification project to predict social media addiction among university students using machine learning.

## Overview

This project investigates whether social media addiction can be predicted from demographic and behavioural survey data. Using a dataset of 631 students aged 18–25, we frame the problem as a binary classification task and compare four machine learning models. A key finding of the analysis is the identification of **indirect data leakage** from three highly correlated features, which led to a second round of modelling on a cleaned dataset.

The target variable is derived from the **Addicted_Score** (Bergen Social Media Addiction Scale, 1–10): students scoring **≥ 7** are classified as addicted (1), others as non-addicted (0).

## Research Question

*Can we predict social media addiction from demographic, behavioural, and mental health indicators — and which features are most predictive?*

## Dataset

- **Source:** [Kaggle — Student Social Media & Relationships](https://www.kaggle.com/datasets/adilshamim8/social-media-addiction-vs-relationships)
- **Size:** 631 observations after filtering (original: 705), 12 features
- **Platforms retained:** Instagram, TikTok, Facebook, WhatsApp, Twitter, LinkedIn (frequency > 20)
- **Key features:** Age, Avg Daily Usage Hours, Sleep Hours Per Night, Mental Health Score, Conflicts Over Social Media, Most Used Platform, Academic Level, Relationship Status, Affects Academic Performance

## Methodology

### Preprocessing
- Dropped `Student_ID` and `Country` (non-informative)
- OrdinalEncoder for `Academic_Level`
- OneHotEncoding for categorical variables (Gender, Platform, Relationship Status)
- StandardScaler for numerical features
- Binary target: `Addicted_Score >= 7` → 1, else 0

### EDA Highlights
- Strong correlations identified: `Conflicts_Over_Social_Media` vs `Mental_Health_Score` (r = 0.888), `Avg_Daily_Usage_Hours` vs `Conflicts` (r = 0.800)
- Top predictors via Random Forest feature importance: `Mental_Health_Score` (34.4%), `Affects_Academic_Performance` (23.4%), `Conflicts_Over_Social_Media` (16.7%)

### Models Compared (Full Dataset)
| Model | Train Accuracy | Test Accuracy | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 100% | **99.21%** | 0.998 |
| Random Forest | 100% | **99.21%** | — |
| SVM (RBF, C=100, γ=10) | 100% | 88.19% | — |

### Data Leakage Investigation
Near-perfect accuracy raised concerns about indirect leakage. Three features with correlation > 0.79 with the target were identified and removed:
- `Mental_Health_Score` (r = −0.85 with target)
- `Conflicts_Over_Social_Media` (r = +0.79)
- `Affects_Academic_Performance` (r ≈ ±0.89, near-duplicate of target)

### Models on Cleaned Dataset (Leakage-Free)
| Model | Train Accuracy | Test Accuracy | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 91.07% | **88.98%** | — |
| Random Forest | 92.86% | 88.19% | — |
| SVM (RBF, C=10, γ=0.1) | 94.05% | **90.55%** | — |
| MLP Neural Network | 94.44% | **90.55%** | **0.966** |

Top features on cleaned dataset: `Sleep_Hours_Per_Night` (40.1%), `Avg_Daily_Usage_Hours` (37.9%)

## Key Findings

- Initial near-perfect accuracy (99.21%) was driven by indirect data leakage from proxy features
- After removing leaking features, models stabilised at **88–91% test accuracy**, representing genuine predictive power
- SVM and MLP Neural Network outperform simpler models on the cleaned dataset
- `Avg_Daily_Usage_Hours` and `Sleep_Hours_Per_Night` are the strongest leakage-free predictors of addiction

## Repository Structure

```
├── Notebook_1.ipynb                      # Full pipeline: EDA, preprocessing, modelling, leakage analysis
├── StudentsSocialMediaAddiction.csv      # Dataset (download from Kaggle link above)
└── README.md
```

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
tensorflow
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

## Authors

Leonardo Trapani, Panigada, Scotti — *Empirical Methods for Finance*, Erasmus School of Economics, 2025
