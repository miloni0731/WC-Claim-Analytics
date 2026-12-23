<img src="assets/cover.svg" width="100%" alt="Which claims will cost most?">

<h3 align="center">Spotting the workplace injury claims that turn expensive</h3>

<p align="center"><img src="https://img.shields.io/badge/Python-9C2F3F?style=flat-square" alt="Python"> <img src="https://img.shields.io/badge/XGBoost-9C2F3F?style=flat-square" alt="XGBoost"> <img src="https://img.shields.io/badge/scikit--learn-9C2F3F?style=flat-square" alt="scikit-learn"> <img src="https://img.shields.io/badge/SMOTE-9C2F3F?style=flat-square" alt="SMOTE"> <img src="https://img.shields.io/badge/Streamlit-9C2F3F?style=flat-square" alt="Streamlit"></p>

About 1 claim in 10 becomes a high-cost one. This project learns from 57,740 past claims and flags the risky ones, so a person can look at them early.

<img src="assets/steps.svg" width="100%" alt="How it works, in four steps">

## Results

<table>
<tr>
<td align="center" width="33%"><h2>99.4%</h2>of high-cost claims caught</td>
<td align="center" width="33%"><h2>10</h2>missed, out of 1,745</td>
<td align="center" width="33%"><h2>0.903</h2>ROC-AUC</td>
</tr>
</table>

Tested on 17,322 claims the model had never seen.

**Reading the picture above:** it shows a typical 100 claims. The solid dots are the 10 high-cost claims, and the model catches practically all of them. The rings are about 45 ordinary claims it also flags. The small dots are the 45 it leaves alone.

> [!IMPORTANT]
> **That is the trade-off.** I tuned the model to miss almost nothing, so it raises many false alarms: only 18.2% of flagged claims are really high-cost, and overall accuracy is 55.0%. Before tuning, it caught 85.9% with 29.5% precision.

## What the data showed

<table>
<tr>
<td align="center" width="50%"><h2>70.8%</h2>of claims <b>in litigation</b><br>were high-cost</td>
<td align="center" width="50%"><h2>6.4%</h2>of claims <b>without litigation</b><br>were high-cost</td>
</tr>
</table>

<details>
<summary><b>See the full test results</b></summary>

<br>

<img src="outputs/tuned_fast_confusion_matrix.png" width="460" alt="Confusion matrix of the tuned model">

A second model predicts litigation itself, with a ROC-AUC of 0.865. The full modelling notebook is in `jupyter_notebooks.zip`. The claims data is not included.

</details>

## The process, step by step

1. **Clean the data.** I started with 57,749 rows and removed 9 empty ones. Date of birth and carrier were mostly blank, so I dropped them. For litigation, I kept "unknown" as its own answer instead of guessing.
2. **Avoid cheating.** The final cost would give the answer away, so I removed it from what the model sees.
3. **Turn words into numbers.** Categories such as state and industry became yes or no columns. Dropping the ones that hardly vary left 43.
4. **Hold back a test.** 30% of the claims (17,322) were set aside, so the model is judged on cases it has never seen.
5. **Balance the examples.** Only about 10% of claims are high-cost. SMOTE adds similar examples to the training data, and only there, so the test stays fair.
6. **Compare models.** XGBoost had the best ROC-AUC (0.902), just ahead of random forest (0.900) and logistic regression (0.889).
7. **Tune for the goal.** I tried 10 combinations of settings, each checked 3 times, and kept the one that missed the fewest high-cost claims.
8. **Check the patterns.** Statistical tests confirmed that claims in litigation cost more on average, and that costs differ between industries.

## What I used, and why

| | What it is | What it does here |
|:--|:--|:--|
| **Recall** | Of all the high-cost claims, how many were caught | The score I tuned for, because a missed claim is the bigger problem |
| **Precision** | Of all the flagged claims, how many were really high-cost | Shows the price of high recall |
| **ROC-AUC** | How well a model ranks risky above safe. 0.5 is guessing and 1 is perfect | Used to compare the three models |
| **XGBoost** | Many small decision trees, each correcting the ones before it | The final model |
| **SMOTE** | Creates new examples of the rare group by blending similar real ones | Gives the model enough high-cost claims to learn from |
| **Randomised search** | Tries random combinations of settings and keeps the best | Tuned the final model |
| **T-test and ANOVA** | Tests of whether a difference in averages is likely to be real | Compared costs by litigation and by industry |
| **pandas and scikit-learn** | Python tools for tables and for machine learning | Cleaning, splitting and testing |
| **Streamlit** | A Python tool for building web apps | The demo app |

## Run it yourself

<details>
<summary><b>Show the steps</b></summary>

<br>

```bash
git clone https://github.com/miloni0731/WC-Claim-Analytics.git
cd WC-Claim-Analytics
python -m venv .venv
.venv\Scripts\activate        # Mac or Linux: source .venv/bin/activate
pip install streamlit pandas joblib scikit-learn xgboost
```

The app looks for the model in a folder called `final_output`, so copy it there first:

```bash
mkdir final_output
cp outputs/best_model.pkl outputs/feature_list.pkl final_output/
streamlit run fapp.py
```

The app asks for 4 details and the model uses 43. The rest stay at zero, so treat its answer as a demonstration.

</details>

---

<p align="center">Built in October 2025<br><b>Miloni Panchal</b> &nbsp;·&nbsp; <a href="https://miloni0731.github.io">Website</a> &nbsp;·&nbsp; <a href="https://www.linkedin.com/in/miloni-panchal/">LinkedIn</a> &nbsp;·&nbsp; <a href="https://github.com/miloni0731">More projects</a></p>
