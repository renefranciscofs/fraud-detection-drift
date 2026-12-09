# Fraud detection in production: what drift and hourly false negatives teach us

*Rene Francisco Ferreira Santos — Software Engineering student (Infnet) and Data Science student (UVV)*

## The problem

Detecting transaction fraud is a classic imbalanced-classification problem: fraud is rare, the cost of error is asymmetric (letting fraud through costs more than reviewing a legitimate transaction), and fraud patterns shift over time. In this case study, the goal was to predict fraudulent transactions with an XGBoost pipeline trained on 2025 historical data and evaluated on December — the out-of-sample month.

## Pipeline and temporal validation

The split was temporal, not random: train on transactions up to October, validate on November, test on December. This matters because fraud is a drift problem — a random split would leak seasonal patterns between sets and artificially inflate metrics.

The pipeline uses `ColumnTransformer` (StandardScaler on numeric features, OneHotEncoder with `handle_unknown="ignore"` on categorical), `XGBoostClassifier` with `scale_pos_weight` compensating for imbalance, and `RandomizedSearchCV` with temporal folds. The selection metric was **PR-AUC** (0.68 on validation) — more honest than accuracy on imbalanced data, because it focuses on the precision × recall balance of the minority class.

## Three operating points, three business decisions

From the validation precision–recall curve, I extracted three thresholds, each representing a risk posture:

```python
precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob_val)
f1 = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-10)
th_aggressive = thresholds[np.argmin(np.abs(recalls[:-1] - 0.85))]   # target recall 85%
th_balanced   = thresholds[np.argmax(f1)]                            # best F1
th_conservative = thresholds[np.argmin(np.abs(precisions[:-1] - 0.85))]  # target precision 85%
```

December results:

| Operating point | Threshold | Precision | Recall | Value captured |
|---|---|---|---|---|
| Aggressive | 0.87 | 0.54 | **0.69** | R$ 50.0k (68.1% of total) |
| Balanced | 0.92 | 0.62 | 0.58 | R$ 42.1k (57.4%) |
| Conservative | 0.99 | 0.85 | 0.005 | R$ 317 (0.4%) |

The *conservative* point is a classic warning sign: 85% precision with 0.5% recall captures almost no fraud. In fraud, **optimizing precision in isolation is a form of inaction**. The *aggressive* point captures 68% of fraudulent value, but at the cost of 1,417 false positives (more operational review load). *Balanced* is the compromise: 62% precision, 58% recall.

## The finding: the model is blind between 20h and 21h

The number that changes the conversation was not in the global metrics. Slicing recall by hour on the test set:

```
20h: 0/203 frauds caught = 0%
21h: 0/243 = 0%
22h: 459/692 = 66%
23h: 422/679 = 62%
(8h–14h: 86%–100%)
```

**Between 20h and 21h, the model catches no fraud at all.** Those two hours concentrate 446 of December's 1,006 false negatives — **44.3% of the month's entire error in 2 of 24 hours**. And the pattern is not random: most of these FNs come from e-commerce transactions.

This is silent drift: the aggregate metrics (PR-AUC, confusion matrix) looked "acceptable", but the model's behavior collapsed in a specific time segment. If monitoring only looks at the aggregate, this hole never appears — and fraud, by definition, migrates to where the model is not looking.

## ML + rules: the cascade as guard-rails

Where the model fails, simple, auditable rules complement it. I evaluated two cascade rules on the full dataset:

- **Auto-clear** (known device + 8h–17h + pharmacy/supermarket/retail): 17.7% of volume released automatically, with a fraud rate of **0.000%** — frees operational capacity at no risk.
- **Auto-flag** (new device + 22h–23h + fuel/food service): 0.7% of volume, with a fraud rate of **58.5%**. Broadened to "new device + 22h–23h, any merchant", the rate holds at 60.0% over 11.7k transactions.

The lesson: rules do not replace the model, but they cover exactly the corners where it is blind (night hours, new devices), while auto-clear returns operational capacity to the team.

## Production lessons

1. **The aggregate metric hides the risk.** PR-AUC 0.68 says "model OK"; hourly recall says "the model does not exist between 20h and 21h". Production monitoring needs to slice by segment — hour, merchant, device type — not just totals.
2. **Choosing a threshold is a business decision, not a technical detail.** The three operating points cost and capture different amounts; the number must be discussed with whoever pays for manual review.
3. **ML and rules coexist.** In fraud, the right answer is layered: a model for the general pattern, rules for known high-risk segments, and auto-clear to return capacity to the team.
4. **Drift is not an event, it is routine.** The temporal split and drift analysis are not extras in a case study — they are part of the job of keeping the model honest month over month.

---

**Repository:** [github.com/renefranciscofs/fraud-detection-drift](https://github.com/renefranciscofs/fraud-detection-drift)
*Full code: `analise_drift_tech2.py` (reproduces the pipeline, the three thresholds, the hourly recall, and the cascade rules).*
