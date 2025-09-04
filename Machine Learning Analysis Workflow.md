# Machine Learning Analysis Workflow

This document outlines the complete workflow for the machine learning analysis presented in our manuscript. All analyses were performed using the **Weka (Waikato Environment for Knowledge Analysis) software, version 3.8.6**.

The workflow consists of data preprocessing, model training, and evaluation, based on a set of 13 predictor variables.

---

## 1. Predictor Variables Used for Modeling

The following baseline characteristics were included as predictor variables in all machine learning models:

- **Fasting Plasma Glucose (FPG)** (continuous)
- **Duration of T2DM** (continuous, months)
- **OLK Duration** (continuous, months)
- **Lesion Size** (continuous, cm²)
- **Lesion Location (Tongue)** (binary: Tongue vs. Non-tongue)
- **Oral Epithelial Dysplasia (OED) Grade** (categorical)
- **Tobacco Use** (binary: Yes vs. No)
- **Alcohol Consumption** (binary: Yes vs. No)
- **Other Systemic Diseases** (binary: Yes vs. No)
- **Personal History of Malignancy** (binary: Yes vs. No)

---

## 2. Data Preprocessing

The raw dataset (165 instances) was prepared for modeling using a sequence of two unsupervised filters in the Weka Preprocess tab. The filters were applied in the following order:

### Filter 1: Normalization
- **Purpose:** To scale all numeric attributes to a standard range [0, 1]. This ensures that variables with larger ranges do not dominate the model training process.
- **Weka Filter:** `weka.filters.unsupervised.attribute.Normalize`
- **Parameters:** Default settings were used (Scale=1.0, Translation=0.0).

### Filter 2: Conversion of Multi-Class Attributes to Binary
- **Purpose:** To convert the categorical `OED Grade` attribute into a set of binary (0/1) attributes (one-hot encoding).
- **Weka Filter:** `weka.filters.unsupervised.attribute.NominalToBinary`
- **Parameters:** Default settings were used.

The final preprocessed dataset was then used for all subsequent classifier training and evaluation.

---

## 3. Model Training and Evaluation

Three different machine learning algorithms were trained and evaluated to build the prediction model:

1.  **Random Forest**
2.  **Lasso Logistic Regression** (implemented via the `LibLINEAR` package with solver type `L1R_LR`)
3.  **Linear Support Vector Machine (SVM)** (implemented via the `SGD` classifier)

Model performance was robustly assessed using a **10-fold cross-validation** strategy. Key performance metrics are reported in the main manuscript. The detailed Weka outputs for each model, showing the specific variable weights and performance metrics, are available upon reasonable request.
