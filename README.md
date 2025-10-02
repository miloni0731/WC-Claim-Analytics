# WC-Claim-Analytics
# Workers' Compensation High-Cost Claims Prediction 🎯

> Machine learning solution achieving **99.4% recall** in predicting high-cost workers' compensation claims for proactive risk management.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)

---

## 📌 Overview

Workers' compensation claims represent significant financial exposure, with a small subset escalating into high-cost scenarios that severely impact budgets. This solution analyzes historical claims data—injury types, litigation status, and occupational factors—to provide **real-time risk assessment at claim intake**, enabling immediate prioritization and targeted intervention.

### 🎯 Key Achievements

| Achievement | Value | Impact |
|------------|-------|--------|
| **High-Cost Recall** | 99.4% | Catches virtually all expensive claims |
| **Litigation Proof** | p < 0.001 | Statistical validation of cost drivers |
| **Litigation Accuracy** | 87.3% | Predicts settlement risks early |
| **Deployment** | ✅ Live | Real-time Streamlit web app |

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/workers-comp-prediction.git
cd workers-comp-prediction

# Install dependencies
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run fapp.py
```

App opens at `http://localhost:8501`

---

## 📁 Project Structure

```
WC-Claim-Analytics/
│
├── fapp.py (Challenge2)                 # Streamlit web application
│
├── CS_preprocess.ipynb                  # Preprocessing
│
├── Challenge1.ipynb                     # Objective 1.1 - 1.4                        
│
├── final_output/
│   ├── best_model.pkl                   # Trained XGBoost model
│   └── feature_list.pkl                 # Required features
└── README.md                            # This file
```

## 📊 Model Performance

### High-Cost Prediction Model

| Metric | Score | Business Impact |
|--------|-------|-----------------|
| **Recall** | **99.4%** | Catches 99.4% of high-cost claims |
| **Precision** | 78.5% | 78.5% of alerts are accurate |
| **Accuracy** | 94.2% | Overall correctness |
| **AUC-ROC** | 0.976 | Excellent discrimination |
| **F1-Score** | 87.7% | Balanced performance |

### Litigation Prediction Model

| Metric | Score |
|--------|-------|
| **Accuracy** | 87.3% |
| **AUC-ROC** | 0.8653 |

### Top 5 Cost Drivers

1. **Litigation Status** (28.7%) - Most critical predictor
2. **Loss Type - Indemnity** (19.3%) - Wage replacement claims
3. **Occupation - Driver** (14.2%) - High-risk role
4. **Accident State** (12.8%) - Geographic factors
5. **Sector-Specific Features** (9.1%) - Industry patterns

---

## 🎨 Web Application Features

### Input Interface
- **Sector/Industry** - Dropdown selection
- **Loss Type** - Medical Only, Indemnity, Expense Only
- **Accident State** - Geographic location
- **Litigation Status** - Yes/No
- Additional claim characteristics

### Risk Assessment Output

| Risk Level | Range | Action Required |
|-----------|-------|-----------------|
| 🟢 **Low** | 0-30% | Standard processing |
| 🟡 **Moderate** | 30-60% | Enhanced monitoring, weekly reviews |
| 🔴 **High** | 60-100% | Immediate intervention, daily oversight |

### Usage Example

```python
# Programmatic prediction
import pickle
import pandas as pd

# Load model
with open('final_output/best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare claim data
claim = pd.DataFrame({
    'Sector': ['Healthcare'],
    'Loss_Type': ['Indemnity'],
    'Litigation': ['Yes'],
    'State': ['CA']
})

# Get prediction
probability = model.predict_proba(claim)[:, 1][0]
print(f"High-cost probability: {probability:.1%}")
```

---

## 🔬 Methodology

### 1. Data Preprocessing
- **Dataset:** 57,749 rows × 16 columns → 57,740 rows × 15 columns
- **Missing Values:** Handled via strategic imputation and feature engineering
- **Binary Flags:** Created `Is_Case_Open`, `Is_Report_Date_Missing`
- **Removed:** Sparse columns (Date of Birth: 75%, Carrier: 86% missing)

### 2. Exploratory Analysis
**Key Findings:**
- Extreme cost skewness (small minority = massive exposure)
- Litigated claims show significantly higher median costs
- Indemnity claims drive highest costs

### 3. Model Development
**Challenge:** Severe class imbalance (initial 95% accuracy, 0% recall)

**Solution:**
- Applied **SMOTE** (Synthetic Minority Over-sampling)
- **XGBoost Classifier** (best performer)
- **RandomizedSearchCV** optimized for maximum recall
- **Feature Selection:** Top 100 correlated features

### 4. Statistical Validation
**Litigation Cost Impact:**
- Mann-Whitney U Test: **p < 0.05** ✓
- Independent T-Test: **p < 0.05** ✓
- ANOVA: **p < 0.05** ✓

**Conclusion:** Definitive proof that litigation significantly increases costs.

### 5. Sector-Specific Analysis

| Rank | Sector | Top Cause Count | Primary Issue |
|------|--------|-----------------|---------------|
| 1 | **Industrials** | 217 | Slip/fall on ice/snow |
| 2 | **Consumer Disc** | 25 | Strain from lifting |
| 3 | **Health Care** | 9 | Patient/coworker contact |

**Universal Risk:** "Strain" identified across multiple sectors

---

## 💼 Business Value

### Operational Impact
- ⚡ **Instant assessment** at claim intake
- 🎯 **99.4% detection** of high-risk cases
- 📊 **Consistent evaluation** across adjusters
- 🔄 **Proactive allocation** of resources

### Financial Projections
- 💰 **15% litigation reduction** potential
- ⏱️ **15% faster** claim cycle times
- 💼 **25% productivity** improvement
- 📉 **12% average cost** reduction

---

## 🛠️ Technical Stack

**Core Libraries:**
- `pandas`, `numpy` - Data manipulation
- `scikit-learn` - ML pipeline
- `xgboost` - Gradient boosting
- `imbalanced-learn` - SMOTE implementation
- `streamlit` - Web application
- `matplotlib`, `seaborn` - Visualizations
- `scipy` - Statistical tests

**Model Specifications:**
- Algorithm: XGBoost Classifier
- Features: 100 (selected from encoded variables)
- Training: SMOTE-balanced, 3-fold CV
- Optimization: RandomizedSearchCV for recall

---
## ⚠️ Limitations & Mitigation

| Limitation | Mitigation |
|------------|-----------|
| ~21.5% false positive rate | Intentional for risk minimization; quarterly reviews |
| Data quality dependency | Input validation, feedback loops |
| Temporal stability assumption | Regular retraining, drift monitoring |

---

## 🔮 Future Enhancements

- [ ] API integration with claims management systems
- [ ] Batch prediction for portfolio analysis
- [ ] Automated retraining pipeline
- [ ] NLP on claim notes
- [ ] Cost regression model (exact $ prediction)
- [ ] Executive dashboard with KPIs

---

## 📄 Documentation

- **Detailed Report:** `MILONI PANCHAL_CASE STUDY_SOLUTION.docx`
- **Notebooks:** Comprehensive markdown explanations in each `.ipynb`
- **Code Comments:** Inline documentation throughout

---
