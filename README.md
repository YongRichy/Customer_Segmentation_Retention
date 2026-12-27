# Customer_Segmentation_Retention
ML Project: Customer segmentation, churn prediction, and CLV analysis on 10,000+ bank customers
# Customer Segmentation and Retention Analysis
### Predicting Churn and Identifying At-Risk Customers 
### In Retail Banking

**Author:** Success Chukwuka  
**Tools:** Python | Pandas | NumPy | Matplotlib | 
Seaborn | Scikit-learn | Google Colab  
**Dataset:** Kaggle - Bank Churners (Credit Card Customers)  
**Status:** Completed

---

## The Business Problem

Banks lose significant revenue every time a customer churns.
The challenge is that most customers do not announce they are
leaving. They quietly disengage, reduce activity and eventually
close their accounts.

This project asks three questions a bank needs answered before
it is too late:

- Which customers are at risk of leaving?
- How valuable are those customers to the business?
- What should the bank do about it right now?

---

## The Dataset

| Property | Detail |
|---|---|
| Source | Kaggle - Bank Churners Dataset |
| Rows | 10,127 customers |
| Original Columns | 23 |
| Working Columns | 21 (2 leakage columns dropped) |
| Missing Values | None confirmed via df.isnull().sum() |
| Class Balance | 83.93% retained, 16.07% churned |

**Key features used in this analysis:**

| Feature | Description |
|---|---|
| Customer_Age | Age of the customer |
| Credit_Limit | Maximum credit available |
| Total_Trans_Amt | Total transaction amount over 12 months |
| Total_Trans_Ct | Total number of transactions over 12 months |
| Months_Inactive_12_mon | Months of inactivity in last 12 months |
| Total_Revolving_Bal | Outstanding revolving balance |
| Attrition_Flag | Churn label and target variable |
| Contacts_Count_12_mon | Bank contact frequency in 12 months |
| Avg_Utilization_Ratio | Credit utilization rate |

---

## Project Structure
---

## My Approach

### Section 1: Problem Definition
Defined the business questions and identified the target
variable: Attrition_Flag indicating whether a customer
churned or was retained.

### Section 2: Data Loading and Inspection
Loaded the dataset using Pandas. Dropped the two leakage
columns flagged by Kaggle that would artificially inflate
model performance. Confirmed 10,127 rows and 21 working
columns.

### Section 3: Data Quality Check
Ran df.isnull().sum() across all columns. Confirmed zero
missing values. No imputation was required.

### Section 4: Exploratory Data Analysis
Investigated distributions, class balance and behavioral
differences between churned and retained customers using
Matplotlib and Seaborn visualizations.

### Section 5: Feature Engineering
Created three features: Transaction_Intensity, Credit_Utilization and Inactivity_Score (months inactive divided by months on book). 
Transaction_Intensity ranked 5th in the final feature importance chart. 
Inactivity_Score ranked 10th, so it supports the picture but does not drive it.

### Section 6: Customer Segmentation with K-Means
Applied K-Means clustering to segment customers into
distinct behavioral groups. Used the Elbow Method to
determine the optimal number of clusters.
The clusters describe customer behavior. They are not used as model inputs.

### Section 7: Churn Prediction Modeling
Built three classification models: Logistic Regression as a baseline, Random Forest and Gradient Boosting. Scaling sits inside a scikit-learn Pipeline. I split the data first with a stratified 80/20 split, then ran 5-fold stratified cross-validation on the training set. I report cross-validation and test AUC-ROC, chosen because accuracy is misleading on imbalanced data.

### Section 8: Feature Importance Analysis
Extracted and visualized feature importance from the
Random Forest model to identify the strongest behavioral
drivers of churn.

### Section 9: Business Recommendations
Translated model outputs into a tiered retention strategy
based on customer lifetime value and churn probability.

---

## Key Findings

**Finding 1: The dataset is significantly imbalanced**
16.07% of customers churned versus 83.93% who stayed.
This imbalance makes accuracy an unreliable metric and
AUC-ROC the correct evaluation choice.

**Finding 2: Churned customers show clear behavioral signals**
On average, churned customers made 45 transactions versus 69, had 2.7 inactive months versus 2.3, used 16% of their credit limit versus 30%, and contacted the bank 3.0 times versus 2.4. These differences are large enough for a model to separate the two groups.

**Finding 3: High contact frequency is a warning signal**
Customers who churned contacted the bank more often than
those who stayed. 

**Finding 4: Low credit utilization goes with churn**
Churned customers used far less of their credit. Their average utilization was 0.16 versus 0.30 for retained customers. The dataset is a single snapshot, so it cannot show when the drop began.

**Finding 5: A possible link to fraud detection**
Inactivity and falling transaction activity are also signals used in fraud monitoring. This project has no fraud labels, so it does not test that link. It is the research direction I want to pursue next.

---

## Customer Segments Identified

Using K-Means clustering with 4 clusters determined by
the Elbow Method:

| Segment | Churn rate | Profile | Action |
|---|---|---|---|
| High-Value Transactors | 15.0% | Highest spend, only 2.2 products | Cross-sell to deepen the tie |
| Low-Value At-Risk | 21.7% | Lowest spend, highest churn | Low-cost reactivation |
| Credit-Reliant Stable | 7.9% | High credit utilization, lowest churn | Maintain, offer limit increases |
| New Low-Engagement | 15.7% | Shorest tenure, most inactive | Onboarding nudges |

---

## Model Performance

| Model | CV AUC (5-fold) | Test AUC |
|---|---|---|
| Logistic Regression | 0.935 +/- 0.005 |0.931 |
| Random Forest | 0.990 +/- 0.002 |0.987 |
| Gradient Boosting | 0.990 +/- 0.002 |0.988 |

**Why AUC-ROC?**
A model that predicts every customer stays would achieve
84% accuracy on this dataset and still be completely
useless. AUC-ROC measures how well the model separates
churners from non-churners regardless of class imbalance.
An AUC of 0.988 means the Gradient Boosting model
correctly ranks a churner above a non-churner 98.8% of
the time.

---

## Top Churn Predictors

Based on Random Forest feature importance:

1. Total_Trans_Amt: total transaction amount
2. Total_Trans_Ct: transaction count over 12 months
3. Total_Ct_Chng_Q4_Q1: Change in transaction count from Q1 to Q4
4. Total_Revolving_Bal: revolving balance
5. Transaction_Intensity: engineered feature, average per transaction

---

## Business Recommendations

A tiered retention strategy based on churn probability
and customer lifetime value:

**Tier 1: High CLV and High Churn Risk**
These are the customers worth spending money to keep.
Assign relationship managers, offer personalised
incentives and contact them before they disengage further.
In the test set, the model flagged 48 customers with a churn probability of 70% or more and above-median CLV. Their average churn probability was 83% and their average CLV was 1,875 

**Tier 2: Low CLV and High Churn Risk**
Deploy low-cost automated campaigns. Email sequences,
app notifications and targeted offers. Do not overspend
on customers whose lifetime value does not justify
high-touch retention.

**Tier 3: High CLV and Low Churn Risk**
Protect this segment with loyalty rewards and exclusive
benefits. Maintain engagement proactively rather than
reactively.

**Tier 4: Low CLV and Low Churn Risk**
Monitor passively. Standard communication cadence.
No special intervention required.

This tiered approach maximizes retention ROI instead of
treating all customers the same way.

---

## What I Would Do Next

With more time and data I would apply SMOTE or class
weighting to further address the class imbalance during
model training. I would also build a real-time scoring
pipeline that flags at-risk customers automatically as
new transaction data arrives, moving this from a static
analysis to a live retention tool.

The fraud detection connection identified in this project
also opens a research direction worth pursuing: building
a unified behavioral model that detects both churn risk
and anomalous financial activity from the same feature
set simultaneously.

---

## How to Run This Project

1. Clone or download this repository
2. Open the notebook in Google Colab
3. Upload BankChurners.csv to your Colab session or
   mount your Google Drive
4. Run all cells in order from top to bottom

---

## About the Author

I am a Data Analyst transitioning into Data Science,
based in Lagos, Nigeria. This project was
completed during the TechCrush Data Science Bootcamp,
where I was selected from over 31,000 applicants across
41 countries for a 95% fee waiver scholarship.

My long-term research interest focuses on AI-driven
fraud detection for small businesses. This project
represents the first step in building that research
foundation publicly.

📧 chukwukasuccess.cs@gmail.com  
💼 LinkedIn: https://www.linkedin.com/in/successchukwuka  
🐙 GitHub: https://github.com/YongRichy

---

*If you are a hiring manager, researcher or fellow data
practitioner, I welcome feedback, collaboration and
conversation.*
