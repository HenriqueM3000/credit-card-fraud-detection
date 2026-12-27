# Credit Card Fraud Detection

My solution to the DIO challenge **Detecção de Anomalias em Transações em Python** (Anomaly Detection in Transactions with Python). The notebook loads real credit card transactions, deals with class imbalance, compares three models and explains what led a transaction to be flagged as fraud.

- **Notebook:** [`card_fraud_detection.ipynb`](card_fraud_detection.ipynb), with all outputs saved
- **Dependencies:** [`requirements.txt`](requirements.txt)

## The problem

The dataset has 284,807 transactions, and only 492 of them (0.17%) are fraud. A model that answers "not fraud" for everything is right more than 99.8% of the time and catches nothing, so accuracy says very little here.

That is why I evaluated the models on the **fraud class**:

- **Recall:** of the actual frauds, how many the model found.
- **Precision:** of the transactions flagged as fraud, how many really were fraud.
- **F1:** balances the two.

## Data preparation

1. Checked the proportion of frauds with `value_counts(normalize=True)`.
2. Created `Amount_log` with `np.log1p`, because the transaction amount is very skewed.
3. Split the data into 80% training and 20% test with `stratify`, keeping the same proportion of frauds in both (394 in training, 98 in test).
4. Standardized `Amount_log` with a `StandardScaler` fitted only on the training set, so no information leaks from the test set. In the tuning step, a scaler inside the `Pipeline` standardizes all columns.

## Model comparison

Results for the fraud class on the test set (98 frauds):

| Model | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.5 | 0.84 | 0.73 | 0.78 |
| Random Forest (`class_weight='balanced'`) | 0.5 | 0.92 | 0.81 | 0.86 |
| XGBoost | 0.5 | 0.90 | 0.80 | 0.84 |
| **Random Forest in the Pipeline (chosen)** | **0.3** | **0.81** | **0.87** | **0.84** |
| Random Forest from `GridSearchCV` | 0.3 | 0.36 | 0.89 | 0.51 |

Random Forest and XGBoost both beat the baseline. For the Random Forest, the precision-recall curve is more informative than the ROC curve, which looks excellent even on such an imbalanced problem:

| ROC curve (AUC = 0.97) | Precision-recall curve (AP = 0.87) |
|---|---|
| ![ROC curve](images/roc_curve.png) | ![Precision-recall curve](images/precision_recall_curve.png) |

## Decision threshold

I lowered the threshold from 0.5 to **0.3** to catch more frauds. For the Random Forest, recall rose from 0.81 to 0.87, while precision fell from 0.92 to 0.81. Missing a fraud is usually worse than reviewing an extra alert, so I accepted that trade.

`GridSearchCV`, choosing by recall, picked `max_depth=10` and `n_estimators=50`. With the 0.3 threshold, that model gains only 0.02 of recall and its precision drops to 0.36, so most of its alerts are false alarms. That is why I did not choose it: recall matters most, but not on its own.

## What SHAP showed

I ran SHAP on the `GridSearchCV` model, using all 98 test frauds plus 200 normal transactions.

- `V14`, `V12`, `V4` and `V10` weigh the most.
- Low values of `V14`, `V12` and `V10`, and high values of `V4`, push the prediction towards fraud.
- The transaction amount matters little.

![SHAP summary](images/shap_summary.png)

The notebook also explains a single decision. In the fraud below, very low values of `V14`, `V10` and `V12` were what most led the model to flag it:

![SHAP explanation of one fraud](images/shap_single_fraud.png)

## What I changed from the Expert's version

- **Random Forest in the `Pipeline` with threshold adjustment:** one of the ideas suggested in the challenge, and the model I ended up choosing.
- **`GridSearchCV` on the Random Forest:** I searched over `n_estimators` and `max_depth`, then compared the result with the untuned model instead of assuming it was better.

## Limitations and next steps

- The 0.3 threshold was not tuned on a separate validation set.
- XGBoost and Logistic Regression were trained without extra weight for the fraud class, so the comparison with the Random Forest is not fully even.
- Logistic Regression did not fully converge, probably because `Time` and `Amount` were not standardized for it.
- Next, I would like to compare undersampling and oversampling.

## How to run

The dataset is not in the repository because it exceeds GitHub's 100 MB limit. The notebook reads it directly from [this link](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).

**Google Colab:** open the notebook and choose Runtime → Run all.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook card_fraud_detection.ipynb
```
