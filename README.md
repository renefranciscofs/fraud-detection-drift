# Fraud Detection — Drift Monitoring & Operating-Point Analysis

Transaction fraud detection with **XGBoost**: temporal validation, threshold operating points, hourly recall-drift analysis, and a rule-based cascade as guard-rails. Built as part of a real-world selection-process case study.

> **Data note:** the transaction dataset belongs to a confidential selection-process case and is **not redistributable** — it is not included in this repository. Scripts expect it locally (see [Data](#data)).

## Highlights

- **End-to-end XGBoost pipeline** — `ColumnTransformer` (StandardScaler for numeric features, OneHotEncoder with `handle_unknown="ignore"` for categorical), `scale_pos_weight` for class imbalance, `RandomizedSearchCV` with **temporal folds** and PR-AUC as the selection metric (0.68 on validation)
- **Temporal split, not random** — train ≤ Oct, validation Nov, test Dec (out-of-sample month); a random split would leak seasonal patterns and inflate metrics
- **Three operating points** derived from the validation precision–recall curve, each framed as a business decision (see table below)
- **Key finding — silent drift:** the model captures **0 fraud between 20h–21h** — 446 of December's 1,006 false negatives, i.e. **44.3% of the month's error concentrated in 2 of 24 hours**, invisible in aggregate metrics
- **Rule cascade as guard-rails:** auto-clear releases 17.7% of volume with a 0.000% fraud rate; auto-flag targets a segment with a 58.5% fraud rate

## Results (December — out-of-sample)

| Operating point | Threshold | Precision | Recall | Value captured |
|---|---|---|---|---|
| Aggressive | 0.87 | 0.54 | **0.69** | R$ 50.0k (68.1% of fraud) |
| Balanced | 0.92 | 0.62 | 0.58 | R$ 42.1k (57.4%) |
| Conservative | 0.99 | 0.85 | 0.005 | R$ 317 (0.4%) |

The *conservative* point is a cautionary tale: 85% precision at 0.5% recall captures almost no fraud — optimizing precision alone is a form of inaction. The *aggressive* point captures 68% of fraudulent value at the cost of 1,417 false positives (operational review load). *Balanced* is the compromise.

**Hourly recall (December, @ balanced threshold):**

```
20h: 0/203 frauds caught = 0%
21h: 0/243 = 0%
22h: 459/692 = 66%
23h: 422/679 = 62%
(8h–14h: 86%–100%)
```

## Structure

| File | Purpose |
|---|---|
| `analise_drift_tech2.py` | Reproduces the exact pipeline, the three thresholds, hourly recall by hour, and the cascade rules |
| `tabela_horas_dez.py` | Hour-by-hour and time-band tables for December; saves predictions to `predicoes_dez.pkl` |
| `article_drift_fraud.md` | Technical write-up: findings, production lessons, ML + rules coexistence |

## Data

Place the following files in the repository root to run the scripts:

- `transacoes_historico_2025.csv` — 2025 transaction history (target month: December)
- `transacoes_jan2026.csv` — January 2026 transactions (reference month)

Key columns: `datahora_transacao`, `valor_transacao`, `flag_fraude`, `tipo_estabelecimento`, `nome_estabelecimento`, `cidade`, `cidade_regiao`, `device_type`, `is_new_device`, `turno`, `valor_categoria`, `temperatura_celsius`, `score_interno`.

## Run

```bash
pip install -r requirements.txt
python analise_drift_tech2.py      # ~2–4 min (retrains the pipeline)
python tabela_horas_dez.py         # hour-by-hour tables + saved predictions
```

## Production lessons (full discussion in the article)

1. **Aggregate metrics hide risk** — PR-AUC 0.68 says "model OK"; hourly recall says "the model does not exist between 20h and 21h". Monitoring must slice by segment (hour, merchant, device), not only totals.
2. **Choosing a threshold is a business decision**, not a technical detail — the three operating points cost and capture different amounts; the number must be discussed with whoever pays for manual review.
3. **ML and rules coexist** — in fraud, the right answer is layered: a model for the general pattern, rules for known high-risk segments, auto-clear to return operational capacity.
4. **Drift is routine, not an event** — temporal splits and drift analysis are part of keeping the model honest month over month.
