# CAUSALGUARD-EDGE – XGBoost Risk Classification Evaluation

## Overview

This folder contains illustrative evaluation graphs for the XGBoost-based pedestrian–vehicle interaction risk classification component of CAUSALGUARD-EDGE.

The evaluation demonstrates a comparison between:

- **Threshold-Based Classification:** Risk classification using predefined safety-indicator thresholds.
- **XGBoost Classification:** Machine-learning-based classification using multiple pedestrian–vehicle interaction features.

**Important:** The results in this folder are generated using a synthetic dataset for demonstration of the evaluation methodology. They are not measured performance results from the actual traffic-video dataset or deployed application.

## 1. Classification Accuracy Comparison

**File:** `01_accuracy_comparison.png`

- Threshold-based baseline accuracy: 42.65%.
- XGBoost illustrative accuracy: 85.80%.
- Illustrative improvement: 43.15 percentage points.
- Demonstrates how a machine-learning classifier can be evaluated against a rule-based baseline.

## 2. Classification Performance Metrics

**File:** `02_metrics_comparison.png`

The models are compared using four evaluation metrics:

- Accuracy – Overall percentage of correct classifications.
- Macro Precision – Average precision across LOW, MEDIUM and HIGH risk classes.
- Macro Recall – Average recall across all three risk classes.
- Macro F1-score – Balance between precision and recall.

## 3. Confusion Matrix Comparison

**File:** `03_confusion_matrices.png`

- Compares predicted risk classes against synthetic reference labels.
- Diagonal cells represent correct classifications.
- Off-diagonal cells represent incorrect classifications.
- Helps identify classification errors across LOW, MEDIUM and HIGH risk levels.

## 4. Feature Importance Analysis

**File:** `04_feature_importance.png`

The illustrative XGBoost model uses the following input features:

- TTC – Time to Collision.
- PET – Post-Encroachment Time.
- tCPA – Time to Closest Point of Approach.
- dCPA – Distance at Closest Point of Approach.
- Relative Speed – Relative pedestrian–vehicle movement speed.

The feature-importance graph illustrates the relative contribution of these features to predictions made by the model trained on synthetic data.

## Evaluation Methodology

- Generated 8,000 synthetic pedestrian–vehicle interaction records.
- Used a 75:25 training and testing split.
- Created three risk categories: LOW, MEDIUM and HIGH.
- Evaluated a threshold-based baseline and an XGBoost multiclass classifier.
- Compared both models using the same synthetic test dataset.

