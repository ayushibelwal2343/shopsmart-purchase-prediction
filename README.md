# ShopSmart E-Commerce Customer Purchase Prediction

A supervised Machine Learning classification project built using **Logistic Regression** to predict whether an online shopper on **ShopSmart** will complete a purchase (`1`) or leave without buying (`0`) based on customer demographics, browsing activity, shopping cart metrics, and historical engagement.

---

## Project Overview

- **Domain:** E-Commerce
- **Company:** ShopSmart
- **Learning Type:** Supervised Learning (Binary Classification)
- **Algorithm:** Logistic Regression (`scikit-learn`)
- **Dataset:** `Ecommerce_Purchase_Prediction_DataSet.csv` (10,000 customer records, 19 columns)
- **Target Variable:** `Purchase` (`1` = Purchase [64.8%], `0` = No Purchase [35.2%])

---

## Problem Statement

ShopSmart collects session and customer data—such as session duration, pages and products viewed, cart items, cart value, discounts, membership tier, traffic source, and past order history—but lacked an automated way to identify high-intent shoppers during a website visit. This project builds an end-to-end preprocessing and Logistic Regression pipeline to classify customer purchase intent, evaluate model performance, and highlight key behavioral drivers for marketing and conversion optimization.

---

## Methodology & Data Preprocessing

1. **Exploratory Data Analysis (EDA):** Inspected dataset dimensions (`10,000 x 19`), class balance (`6,480` purchases vs. `3,520` non-purchases), missing values across 11 columns, right-skewed outliers (`Cart_Value_INR`, `Session_Duration_Min`, `Pages_Viewed`, `Days_Since_Last_Visit`), and feature correlations.
2. **Train-Test Split:** Performed an **80/20 stratified split** (`8,000` training records, `2,000` test records, `random_state=42`) before fitting transformers to prevent data leakage.
3. **Preprocessing Pipeline (`ColumnTransformer` + `Pipeline`):**
   - **Missing Value Imputation:** Median imputation for numerical features; most-frequent imputation for categorical features.
   - **Outlier Handling:** IQR winsorization (`[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]`) applied to numerical features.
   - **Categorical Encoding:** `OneHotEncoder(handle_unknown="ignore")` for nominal features.
   - **Feature Scaling:** `StandardScaler` applied to numerical features.
4. **Model Training & Inference:** Trained a `LogisticRegression(max_iter=1000, random_state=42)` model and verified new-customer prediction (`89.87%` purchase probability on a sample active session).

---

## Model Performance (Test Set — 2,000 Records)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | `0.6920` (69.20%) |
| **Precision** | `0.7063` (70.63%) |
| **Recall** | `0.8981` (89.81%) |
| **F1-Score** | `0.7908` |
| **ROC-AUC** | `0.7072` |

### Confusion Matrix

| | Predicted: No Purchase (`0`) | Predicted: Purchase (`1`) |
| :--- | :---: | :---: |
| **Actual: No Purchase (`0`)** | 220 (TN) | 484 (FP) |
| **Actual: Purchase (`1`)** | 132 (FN) | 1,164 (TP) |

---

## Key Findings & Business Recommendations

### Findings
- **Top Positive Drivers:** `Cart_Items` (`+0.58`), `Cart_Value_INR` (`+0.41`), `Membership_Type_Premium` (`+0.39`), `Traffic_Source_Email` (`+0.32`), and `Session_Duration_Min` (`+0.27`).
- **Negative Driver:** `Days_Since_Last_Visit` (`-0.21`), showing that returning visitors with longer gaps since their previous visit convert at lower rates.
- **High Buyer Recall:** The model captures nearly **90%** of actual buyers (`Recall = 0.8981`), making it well suited for targeted marketing campaigns.

### Recommendations
1. **Cart-Triggered Checkout Nudges:** Offer timely checkout reminders or small incentives when users add multiple items (`Cart_Items`) or spend longer browsing (`Session_Duration_Min`).
2. **Focus on Email & Premium Loyalty:** Expand personalized email remarketing (`Traffic_Source_Email`) and promote Premium membership benefits, as both strongly align with completed purchases.
3. **Win-Back Campaigns for Dormant Shoppers:** Re-engage users with high `Days_Since_Last_Visit` values using targeted comeback discounts.

---

## Repository Structure

```text
├── ShopSmart_Purchase_Prediction.ipynb       # End-to-end EDA, preprocessing, model training & evaluation notebook
├── Ecommerce_Purchase_Prediction_DataSet.csv # Original dataset (10,000 customer records)
└── README.md                                 # Project documentation, findings & recommendations
