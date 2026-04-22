# 🎮 Elden Ring — Player Churn Prediction

Predict whether a Steam reviewer has **churned** — invested significant time in Elden Ring but stopped playing recently — using playtime statistics, account metadata, and machine learning.

---

## 📌 Overview

Game studios use churn signals to trigger re-engagement campaigns, inform DLC timing, and prioritise live-service updates. This project builds a binary classifier that identifies at-risk players before they disengage entirely.

**Dataset:** Elden Ring Steam reviews — user review text, playtime statistics, and account metadata scraped from the Steam API.

---

## 🗂️ Project Structure

```
Mini_Project_Fixed.ipynb   # Main notebook (end-to-end pipeline)
elden_ring.csv             # Raw Steam review dataset (required)
README.md                  # This file
```

---

## ⚙️ Setup

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap lime
```

### Running the Notebook

1. Place `elden_ring.csv` in the same directory as the notebook.
2. Open `Mini_Project_Fixed.ipynb` in Jupyter or Google Colab.
3. Run all cells top to bottom.

> **Google Colab:** Uncomment the `files.upload()` lines in Section 2 to upload the CSV interactively.

---

## 🔄 Pipeline

| Step | Description |
|------|-------------|
| 1. Data Cleaning | Remove duplicates, fix nulls, fix column name typos, parse timestamps, strip bad playtime rows |
| 2. Churn Label Engineering | Proxy label: `playtime_forever > 300 min` AND `playtime_last_two_weeks < 30 min` |
| 3. EDA | Playtime distributions, churn rate by review sentiment, correlation heatmap |
| 4. Feature Engineering | Extract year/month from timestamps; drop raw text and timestamp columns |
| 5. Train/Test Split | **Temporal holdout** — oldest 80% of reviews for training, newest 20% for testing |
| 6. Random Forest | `n_estimators=100`, `max_depth=10`, 5-fold cross-validation |
| 7. XGBoost | `n_estimators=200`, `learning_rate=0.05`, `max_depth=6`, regularisation |
| 8. Model Comparison | Accuracy, Log Loss, CV mean ± std |
| 9. SHAP | Global feature importance + single-player explanation (XGBoost) |
| 10. LIME | Local model-agnostic explanation for individual predictions |

---

## 🏷️ Churn Label Definition

```python
churn = (author_playtime_last_two_weeks < 30) & (author_playtime_forever > 300)
```

A player is marked **churned (1)** if they have logged at least ~5 hours total but have barely played in the most recent two-week window. Otherwise they are **retained (0)**.

> **Note:** These thresholds are heuristic. In production, validate against actual re-purchase or session data.

---

## 📊 Results

| Model | Test Accuracy | Log Loss | CV Accuracy |
|-------|--------------|----------|-------------|
| Random Forest | — | — | — |
| XGBoost | — | — | — |

*Exact values are populated at runtime and depend on the dataset provided.*

Key findings:
- XGBoost generally outperforms Random Forest on this tabular task.
- `author_playtime_forever` and `author_num_games_owned` are the most influential SHAP features.

---

## ⚠️ Limitations

- **Proxy label** — not ground truth. Validate thresholds with domain knowledge or A/B test data before deployment.
- **Review text excluded** — `clean_review` was engineered but not used in modelling. Adding NLP features (sentiment, TF-IDF) could improve performance.
- **Class imbalance** — depending on the churn rate, SMOTE or class weighting may be needed.

---

## 🚀 Next Steps

1. Add NLP features from review text (sentiment scores, keyword flags)
2. Tune decision thresholds using Precision-Recall curves instead of the default 0.5
3. Wrap the best model in a Flask/FastAPI endpoint for deployment
4. Validate churn thresholds with domain knowledge or A/B test data

---

## 📄 License

For academic / portfolio use. Steam review data is subject to the [Steam API Terms of Service](https://store.steampowered.com/curator/40063966/).
