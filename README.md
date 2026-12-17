# Assessing the Stability and Reliability of SHAP and LIME Explanations Across Repeated Machine-Learning Training Runs for Credit-Default Prediction

## Project Overview

This thesis investigates whether SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-Agnostic Explanations) produce consistent explanations when machine learning models are retrained multiple times on the same data.

## Problem Statement

Machine learning models make great predictions but often don't explain why. For banking, this is dangerous. If a bank denies your credit card, they must explain the decision. This thesis tests: Are SHAP and LIME explanations stable and reliable?

## Dataset
**Records:** 29,965 cleaned customer profiles
**Features:** 23 (payment status, credit limit, bill amounts, payment amounts, etc.)
**Target:** Default vs. No Default
**Split:** 80% training (23,972), 20% testing (5,993)

## Methodology
50 training runs with different random seeds
3 models tested: Logistic Regression, Random Forest, XGBoost
Stability metrics: Spearman correlation, Kendall's Tau, Top-10 Jaccard, Cosine similarity
Why: To measure if explanations stay consistent across retraining

## Key Results

**SHAP Global Explanations**

| Model	Spearman | Kendall Tau | Top-10 | Jaccard |	Stability |
|---|---|---|---|---|
| Logistic Regression |	1.0000 | 1.0000 | 1.0000 | 100% |
| Random Forest | 0.9935 | 0.9592 | 0.9049 | 96% |
| XGBoost | 0.9675 | 0.8829 | 0.8854 | 92% |

**LIME Local Explanations**

| Model	Spearman | Kendall Tau | Top-10 | Jaccard| Stability |
|---|---|---|---|---|
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 100% |
| Random Forest | 0.9813 | 0.9191 | 0.9660 | 96% |
| XGBoost | 0.9330 | 0.8189 | 0.7660 | 87% |

## Main Findings

Both SHAP and LIME are highly stable (>87%) - Explanations remain consistent across 50 retraining cycles
Simpler models are more stable - Logistic Regression: 100%, Random Forest: 96%, XGBoost: 87-92%
SHAP slightly more stable than LIME - Especially for complex models
XGBoost has best predictive performance but slightly less stable explanations - Still reliable enough for banking (87-92%)
Practical implication: Banks CAN use modern complex models AND provide stable explanations

## Top 5 Important Features

PAY_0 (Recent payment status) - 0.455
LIMIT_BAL (Credit limit) - 0.217
BILL_AMT1 (Recent bill) - 0.200
PAY_AMT1 (Recent payment) - 0.125
PAY_AMT2 (Previous payment) - 0.116

## Code
**Notebook:** ExplainableAI.ipynb

**Dataset:** default of credit card clients.xls

**Libraries:** scikit-learn, XGBoost, SHAP, LIME, pandas, numpy, scipy

## Conclusion

SHAP and LIME explanation methods are sufficiently stable (>87%) for use in regulated banking. Even complex models like XGBoost provide reliable explanations when validated properly.

## Author

Bindu Priya
MSc Data Science & AI Student
December 2026
