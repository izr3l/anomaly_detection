# Bank Transaction Anomaly Detection

This project is a Jupyter Notebook–based exploratory analysis and unsupervised anomaly detection workflow built around a banking transactions dataset. The notebook studies transaction behavior from several angles, engineers customer-level behavioral features, and applies unsupervised models to surface suspicious activity patterns.

The central idea is simple: a transaction is not necessarily suspicious because it is large. It becomes much more interesting when it is unusual for that customer, happens at an abnormal time, comes from a new device or IP address, or breaks a normal access pattern.

## Project Goals

The notebook is designed to:

- Understand the structure and quality of the transaction data.
- Explore transaction amount, login, account balance, age, channel, and time-based behavior.
- Measure relationships between numerical features with correlation analysis.
- Prepare the dataset for anomaly detection with encoding and scaling.
- Engineer richer behavioral features that better represent real banking risk.
- Visualize the feature space with t-SNE.
- Detect suspicious records using Isolation Forest and DBSCAN.
- Simulate fraud-like behavior to evaluate the detectors in the absence of real fraud labels.
- Interpret the most anomalous records from a behavioral and cybersecurity perspective.

## Repository Contents

- `anomaly detection.ipynb` - the main notebook containing the full analysis, feature engineering, visualizations, modeling, and evaluation.
- `bank_transactions_data_2.csv` - the source dataset used by the notebook.

## Dataset Overview

The dataset contains transaction-level banking records with 2,512 rows and 16 columns. The main fields include:

- Transaction identifiers and account identifiers.
- Monetary attributes such as `TransactionAmount` and `AccountBalance`.
- Temporal fields such as `TransactionDate` and `PreviousTransactionDate`.
- Behavioral context such as `TransactionType`, `Channel`, `Location`, `DeviceID`, and `IP Address`.
- Customer profile fields such as `CustomerAge` and `CustomerOccupation`.
- Access and activity signals such as `TransactionDuration` and `LoginAttempts`.

The notebook reports no missing values in the dataset, so the preprocessing focuses on encoding, behavioral feature creation, and scaling rather than imputation.

## Workflow Summary

### 1. Dataset Loading and Understanding

The notebook begins by importing the required libraries, loading the CSV file, converting the date columns into datetime format, previewing the data, and printing summary statistics.

### 2. Exploratory Data Analysis

The EDA section examines:

- Transaction amount distribution.
- Login attempt distribution.
- Account balance distribution.
- Customer age distribution.
- Transaction type counts.
- Channel counts.
- Transaction activity by hour.

These plots establish what normal activity looks like before trying to identify unusual behavior.

### 3. Correlation Analysis

The notebook computes a correlation matrix for numerical columns and visualizes it with a heatmap. This step helps reveal which variables move together and which remain mostly independent.

One of the strongest observed relationships is between `CustomerAge` and `AccountBalance`, with a correlation of about 0.32. Most other pairwise correlations are weak, which is useful for anomaly detection because suspicious behavior in banking data is often contextual rather than linearly correlated.

### 4. Data Preprocessing

Preprocessing includes:

- Creating a frequency-encoded version of `Location`.
- One-hot encoding low-cardinality categorical variables:
  - `TransactionType`
  - `Channel`
  - `CustomerOccupation`
- Preparing the encoded feature set for model training.
- Checking for duplicate rows.

### 5. Behavioral Feature Engineering

This is one of the most important parts of the notebook. The raw transaction rows are converted into customer behavior signals such as:

- `TransactionHour`
- `DayOfWeek`
- `IsWeekend`
- `HoursSincePrevious`
- `AmountDeviation`
- `TransactionFrequency`
- `LocationFrequency`
- `IPDiversity`
- `UniqueDevicesUsed`
- `DeviceSwitchRate`
- `HighRiskHour`

These features help the model capture patterns like:

- A transaction amount that is unusual for a specific customer.
- Activity occurring in late-night hours.
- Repeated switching of devices or IP addresses.
- Unusual geographic or channel behavior.

### 6. Feature Scaling

The combined feature matrix is standardized with `StandardScaler` so that monetary, behavioral, and encoded categorical variables are placed on a comparable scale before modeling.

### 7. t-SNE Visualization

t-SNE is used as a visualization aid to project the scaled feature space into two dimensions. The notebook uses it to make behavioral clusters and unusual pockets of activity easier to inspect visually.

Important note: t-SNE is used for visualization only. The anomaly detector itself operates on the full scaled feature space.

### 8. Anomaly Detection

The notebook applies two unsupervised models:

#### Isolation Forest

Isolation Forest is trained on the scaled features with 200 trees and a contamination rate of 5%. The model identifies records that are easier to isolate from normal behavior as suspicious.

The notebook stores:

- `IF_Anomaly` - model prediction as normal or suspicious.
- `IF_Score` - raw anomaly score.
- `RiskScore` - normalized score where larger values indicate higher suspicion.

#### DBSCAN

DBSCAN is run on the t-SNE projection. The notebook estimates `eps` using a k-distance plot and computes an elbow-based threshold. Records marked as noise are treated as suspicious.

### 9. Fraud Simulation

Because the original dataset does not contain ground-truth fraud labels, the notebook simulates fraud-like records by modifying about 5% of the rows. The synthetic suspicious cases include behavior such as:

- Very high transaction amounts.
- Excessive login attempts.
- Shorter transaction durations.
- Unknown devices.
- Suspicious IP addresses.
- Abnormal transaction hours.

This simulation is used only for evaluation and does not represent real fraud labels.

### 10. Evaluation and Interpretation

The notebook compares model predictions against the simulated fraud labels and produces confusion matrices and classification reports. It also inspects the average behavior of normal versus suspicious predictions and highlights the most anomalous transactions by risk score.

## Reported Results

The notebook output shows the following key results:

- Dataset size: 2,512 rows and 16 columns.
- Missing values: none.
- Simulated fraud records: 126, which is about 5% of the dataset.
- Isolation Forest classification report:
  - Accuracy: 0.87
  - Fraud recall: 0.10
  - Fraud precision: 0.06
- DBSCAN classification report:
  - Accuracy: 0.93
  - Fraud recall: 0.03
  - Fraud precision: 0.07

The confusion matrices indicate that both models are much better at identifying normal records than the simulated fraud cases, which is expected in a highly imbalanced anomaly-detection setting. Isolation Forest is more aggressive and catches more suspicious records, while DBSCAN is more conservative and flags fewer of them.

## Behavioral Takeaways

The notebook suggests that suspicious transactions tend to show combinations of the following traits:

- Higher-than-normal transaction amounts.
- More login attempts than typical records.
- Greater account-level deviation from expected amount patterns.
- Wider IP and device diversity.
- Less stable access behavior overall.

The interpretation section reinforces an important point: anomaly detection in banking is rarely about a single feature. Suspicion usually emerges from a pattern of unusual behavior across multiple signals.

## Requirements

The notebook uses the following Python packages:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

Optional but helpful for notebook work:

- jupyter
- ipykernel

## How to Run

1. Open the folder in VS Code, JupyterLab, or another notebook environment.
2. Make sure the CSV file is in the same directory as the notebook.
3. Install the required packages if they are not already available:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel
```

4. Open `anomaly detection.ipynb`.
5. Run the cells from top to bottom.

## Notes and Limitations

- The dataset appears to be unlabeled for true fraud, so evaluation relies on synthetic fraud simulation.
- The reported precision and recall for the fraud class should not be interpreted as production-ready fraud detection metrics.
- t-SNE is only a visualization technique and should not be treated as a stable feature representation for deployment.
- DBSCAN depends heavily on the chosen distance threshold and projection quality, so its results may vary with parameter tuning.

## Possible Next Improvements

- Add real labeled fraud data if available.
- Compare against additional anomaly detectors such as Local Outlier Factor or One-Class SVM.
- Perform hyperparameter tuning for Isolation Forest and DBSCAN.
- Add threshold calibration for the risk score.
- Build a more formal validation pipeline with train-test splits or time-based splits.

## Summary

This notebook provides a complete exploratory and modeling workflow for detecting suspicious banking transactions using unsupervised learning. It combines descriptive analysis, behavioral feature engineering, visualization, anomaly detection, synthetic evaluation, and interpretation into a single end-to-end investigation.

It is well suited for GitHub upload because it clearly documents the analytical path, explains the modeling choices, and produces visual evidence that helps readers understand how suspicious transactions are identified.