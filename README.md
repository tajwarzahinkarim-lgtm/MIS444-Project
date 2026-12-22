# 🧾 Predictive Fraud Detection in Accounts Payable

**Course:** MIS444 — Predictive Analytics in Business
**Author:** [Your Name] · [Your Student ID]
**Problem type:** Classification (fraudulent payment = 1, legitimate payment = 0)

---

## 📌 Project Overview

Accounts-payable (AP) teams release thousands of outgoing payments, and a small share of them are fraudulent. Reviewing everything by hand is slow and expensive, while missing fraud means direct financial loss.

This project builds a machine-learning model that **scores each payment for fraud risk**, so an AP team can auto-pay low-risk payments and focus analyst time on the risky ones.

## 📂 Dataset

- **Source:** [Kaggle — Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (`kartik2112/fraud-detection`)
- **File used:** `fraudTrain.csv` (~1.3 million payments); a random sample of 150,000 rows is used for speed, keeping the natural fraud rate.
- **Target:** `is_fraud` (1 = fraud, 0 = legitimate)

> **Note on data choice:** real accounts-payable data is confidential and no real AP fraud dataset is publicly available on Kaggle. This dataset is the closest interpretable alternative: each row is an outgoing payment, and the **merchant is treated as the vendor**. The pipeline is generic and can be reused on real AP data (which would add invoice/PO matching, duplicate invoice numbers, bank-detail changes, etc.).

## 🔄 Workflow

| # | Step | What was done |
|---|---|---|
| 1 | Data collection | Downloaded from Kaggle with `kagglehub` |
| 2 | Preprocessing | Duplicates, missing values, invalid values, outlier analysis (flagged, **not removed**, since large amounts can be the fraud signal), dropped identifier columns, feature engineering (hour, night flag, age, payer-to-vendor distance, log amount), one-hot encoding, scaling |
| 3 | EDA | Class balance, amount distributions, fraud rate by hour and category, boxplots, correlation heatmap, fraud trend over time |
| 4 | Feature selection | Pearson correlation + Random Forest importance (training data only); kept features chosen by both |
| 5 | Model building | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| 6 | Optimization | `GridSearchCV` (5-fold stratified CV, scored on PR-AUC) for Decision Tree and Random Forest; cost-based decision-threshold tuning |
| 7 | Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix, ROC and PR curves |
| 8 | Business insights | Permutation importance, risk by vendor category, amount simulation, estimated savings, risk tiers |

## 🧠 Key Design Decisions

- **Imbalanced data:** fraud is under 1% of payments, so accuracy is misleading. Models are judged mainly on **Recall, Precision, F1 and PR-AUC**, and use `class_weight='balanced'`.
- **Time-based split:** the oldest 80% of payments train the model and the newest 20% test it, mimicking real deployment and avoiding leakage from the future.
- **No data leakage:** scaling, feature selection, tuning and threshold selection use **training data only**; the final model is chosen by cross-validation, not by the test set.
- **Business-driven threshold:** the cut-off is chosen to minimise *review cost + money lost to missed fraud*, instead of the default 0.5.

## 📊 Results

> ⚠️ Fill this table in with the numbers from **your own run** of the notebook (see the final summary box and Section 7).

| Metric | Value |
|---|---|
| Final model | `[model name]` |
| Decision threshold | `[value]` |
| Recall | `[value]` |
| Precision | `[value]` |
| F1-score | `[value]` |
| ROC-AUC | `[value]` |
| PR-AUC | `[value]` |

**Top predictors of fraud** (from permutation importance, Section 8.1): `[1st]`, `[2nd]`, `[3rd]`

### Charts

Add screenshots of your main charts to an `images/` folder and uncomment the lines below.

<!--
![EDA](images/eda.png)
![Model comparison](images/model_comparison.png)
![Confusion matrix, ROC and PR curves](images/evaluation.png)
![Feature importance](images/feature_importance.png)
-->

## 💼 Business Recommendations

1. **Risk-based screening:** score every payment before release — low risk auto-pay, medium spot-check, high hold and review.
2. **Cost-optimised controls:** re-tune the threshold whenever review cost or average fraud loss changes.
3. **Vendor/category monitoring:** apply stricter approval rules to the highest-risk categories and unusual after-hours payments.
4. **Continuous improvement:** feed investigated alerts back as labels and retrain regularly, because fraud patterns drift.

## ⚠️ Limitations

- Card payments are a **proxy** for AP payments.
- Only *discovered* fraud is labelled; undetected fraud looks legitimate.
- Few positive cases make metrics noisy.
- Fraud patterns change over time (concept drift).
- The dataset is simulated, so real-world performance will differ.

## 🚀 Future Improvements

Vendor and payer behavioural history (rolling counts and amounts), real AP fields (PO/invoice matching, bank-detail changes, duplicate invoices), SMOTE or cost-sensitive learning, SHAP explanations, anomaly detection (Isolation Forest) for new fraud types, and a human-in-the-loop review process.

## ▶️ How to Run

1. Open `AP_Fraud_Detection_Project.ipynb` in Google Colab or Jupyter.
2. Install the Kaggle helper (Colab): `!pip install kagglehub`
3. Add your Kaggle API token (Kaggle → Settings → *Create New Token*). In Colab upload `kaggle.json`; locally place it in `~/.kaggle/`.
4. Run all cells. The Random Forest grid search takes a few minutes; lower `SAMPLE_ROWS` in the imports cell to speed it up.

**Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn, kagglehub

## 📁 Repository Structure

```
├── AP_Fraud_Detection_Project.ipynb   # full project (with saved outputs)
├── README.md
└── images/                            # chart screenshots (optional)
```

## 📚 References

- Kaggle dataset: https://www.kaggle.com/datasets/kartik2112/fraud-detection
- scikit-learn documentation: https://scikit-learn.org
