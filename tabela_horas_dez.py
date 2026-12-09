"""
Hour-by-hour table for the December test set — exact repro of the notebook pipeline.
Generates the full table (frauds, caught, recall, value) and saves the predictions
for future queries without retraining.

Usage: python tabela_horas_dez.py
"""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import precision_recall_curve, confusion_matrix
from scipy.stats import randint, uniform
import xgboost as xgb

# ---------------------------------------------------------------- notebook repro
df = pd.read_csv('transacoes_historico_2025.csv', parse_dates=['datahora_transacao'])
df['hora'] = df['datahora_transacao'].dt.hour
df['dia_semana'] = df['datahora_transacao'].dt.day_name()
df['mes'] = df['datahora_transacao'].dt.month
df['is_new_device'] = df['is_new_device'].astype(int)
df['flag_fraude'] = df['flag_fraude'].astype(int)

train_df = df[df['mes'] <= 10]
val_df = df[df['mes'] == 11]
test_df = df[df['mes'] == 12].reset_index(drop=True)

features_to_drop = ['datahora_transacao', 'nome_cliente', 'codigo_postal', 'flag_fraude', 'mes']
X_train, y_train = train_df.drop(columns=features_to_drop), train_df['flag_fraude']
X_val, y_val = val_df.drop(columns=features_to_drop), val_df['flag_fraude']
X_test, y_test = test_df.drop(columns=features_to_drop), test_df['flag_fraude']

categorical_cols = ['nome_estabelecimento', 'tipo_estabelecimento', 'cidade',
                    'device_type', 'turno', 'valor_categoria', 'cidade_regiao', 'dia_semana']
numeric_cols = ['valor_transacao', 'temperatura_celsius', 'score_interno', 'hora']
preprocessor = ColumnTransformer(
    transformers=[('num', StandardScaler(), numeric_cols),
                  ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)],
    remainder='passthrough')

scale_weight = (len(y_train) - sum(y_train)) / sum(y_train)
mes_train = train_df['mes'].to_numpy()
positions = np.arange(len(mes_train))
cv_folds = [(positions[mes_train < v], positions[mes_train == v]) for v in [7, 8, 9, 10]]

param_dist = {
    'model__max_depth': randint(3, 9),
    'model__learning_rate': uniform(0.01, 0.29),
    'model__n_estimators': randint(100, 500),
    'model__subsample': uniform(0.6, 0.4),
    'model__colsample_bytree': uniform(0.6, 0.4),
    'model__min_child_weight': randint(1, 10),
}
pipe = Pipeline(steps=[('preprocessor', preprocessor),
                       ('model', xgb.XGBClassifier(objective='binary:logistic',
                                                   eval_metric='aucpr',
                                                   scale_pos_weight=scale_weight,
                                                   random_state=42, n_jobs=-1))])
print('Retraining the pipeline (reproduces the notebook; ~2-4 min)...')
search = RandomizedSearchCV(estimator=pipe, param_distributions=param_dist, n_iter=12,
                            scoring='average_precision', cv=cv_folds, random_state=42,
                            n_jobs=-1, verbose=0)
search.fit(X_train, y_train)
xgb_pipeline = search.best_estimator_
print(f'Best CV PR-AUC: {search.best_score_:.4f}')

y_prob_test = xgb_pipeline.predict_proba(X_test)[:, 1]
y_prob_val = xgb_pipeline.predict_proba(X_val)[:, 1]

# thresholds (notebook cell 29)
precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob_val)
f1 = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-10)
ib = np.argmax(f1)
ia = np.argmin(np.abs(recalls[:-1] - 0.85))
ic = np.argmin(np.abs(precisions[:-1] - 0.85))
ths = {'aggressive': thresholds[ia], 'balanced': thresholds[ib], 'conservative': thresholds[ic]}
print(f'Thresholds: agg={ths["aggressive"]:.4f} | bal={ths["balanced"]:.4f} | con={ths["conservative"]:.4f}')

th_bal = ths['balanced']
yp = (y_prob_test >= th_bal).astype(int)
cm = confusion_matrix(y_test, yp)
print(f'CM balanced: {cm.tolist()}')

# save predictions for reuse
out = test_df[['hora', 'dia_semana', 'tipo_estabelecimento', 'is_new_device',
               'valor_transacao', 'flag_fraude']].copy()
out['prob_fraude'] = y_prob_test
out['pred_balanced'] = yp
out.to_pickle('predicoes_dez.pkl')
print('Predictions saved to predicoes_dez.pkl')

# ---------------------------------------------------------------- hour-by-hour table
print('\n=== HOUR-BY-HOUR TABLE (Dec) @ balanced ===')
rows = []
for h in sorted(test_df.hora.unique()):
    g = out[out.hora == h]
    fraudes = int(g.flag_fraude.sum())
    pegas = int(((g.flag_fraude == 1) & (g.pred_balanced == 1)).sum())
    valor_fraude = g.loc[g.flag_fraude == 1, 'valor_transacao'].sum()
    valor_pego = g.loc[(g.flag_fraude == 1) & (g.pred_balanced == 1), 'valor_transacao'].sum()
    rows.append({'hora': h, 'fraudes': fraudes, 'pegas': pegas,
                 'recall': pegas / fraudes if fraudes else np.nan,
                 'valor_fraude': valor_fraude, 'valor_pego': valor_pego,
                 'fn': fraudes - pegas})
t = pd.DataFrame(rows)
t['recall_pct'] = t.recall.map(lambda r: f'{r*100:.0f}%' if not np.isnan(r) else 'n/a')
t['valor_fraude_fmt'] = t.valor_fraude.map(lambda v: f'R${v:,.2f}')
t['valor_pego_fmt'] = t.valor_pego.map(lambda v: f'R${v:,.2f}')
print(t[['hora', 'fraudes', 'pegas', 'recall_pct', 'fn', 'valor_fraude_fmt', 'valor_pego_fmt']].to_string(index=False))

# ---------------------------------------------------------------- time bands
print('\n=== TIME-BAND TABLE (Dec) @ balanced ===')
faixa_labels = ['0-8h', '9-11h', '12-14h', '15-19h', '20h', '21h', '22h', '23h']
def faixa(h):
    if h <= 8: return '0-8h'
    if h <= 11: return '9-11h'
    if h <= 14: return '12-14h'
    if h <= 19: return '15-19h'
    return f'{h}h'
out['faixa'] = out.hora.map(faixa)
rows = []
for f in faixa_labels:
    g = out[out.faixa == f]
    fraudes = int(g.flag_fraude.sum())
    pegas = int(((g.flag_fraude == 1) & (g.pred_balanced == 1)).sum())
    valor_fraude = g.loc[g.flag_fraude == 1, 'valor_transacao'].sum()
    valor_pego = g.loc[(g.flag_fraude == 1) & (g.pred_balanced == 1), 'valor_transacao'].sum()
    rows.append({'faixa': f, 'fraudes': fraudes, 'pegas': pegas,
                 'recall': (pegas / fraudes * 100) if fraudes else np.nan,
                 'fn': fraudes - pegas, 'valor_fraude': valor_fraude,
                 'valor_pego': valor_pego, 'valor_vazado': valor_fraude - valor_pego})
t2 = pd.DataFrame(rows)
t2['recall_fmt'] = t2.recall.map(lambda r: f'{r:.0f}%' if not np.isnan(r) else 'n/a')
t2['valor_fraude_fmt'] = t2.valor_fraude.map(lambda v: f'R${v:,.2f}')
t2['valor_vazado_fmt'] = t2.valor_vazado.map(lambda v: f'R${v:,.2f}')
print(t2[['faixa', 'fraudes', 'pegas', 'recall_fmt', 'fn', 'valor_fraude_fmt', 'valor_vazado_fmt']].to_string(index=False))

print(f'\nDecember totals: {int(out.flag_fraude.sum())} frauds | '
      f'{int(((out.flag_fraude==1)&(out.pred_balanced==1)).sum())} caught | '
      f'{int(((out.flag_fraude==1)&(out.pred_balanced==0)).sum())} FN | '
      f'total fraud value R${out.loc[out.flag_fraude==1,"valor_transacao"].sum():,.2f} | '
      f'leaked R${out.loc[(out.flag_fraude==1)&(out.pred_balanced==0),"valor_transacao"].sum():,.2f}')
