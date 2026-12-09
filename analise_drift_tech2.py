"""
Drift analysis — TECH 2 prep (fraud case study)
Executed on 2026-09-23. Reproduces EXACTLY the pipeline from the submitted notebook
(same thresholds, same confusion matrix, same captured value) and breaks down
December's false negatives by hour.

Usage: python analise_drift_tech2.py
Requires: pandas, numpy, scikit-learn, xgboost, scipy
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

# ---------------------------------------------------------------- thresholds (notebook cell 29)
precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob_val)
f1 = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-10)
ib = np.argmax(f1)
ia = np.argmin(np.abs(recalls[:-1] - 0.85))
ic = np.argmin(np.abs(precisions[:-1] - 0.85))
ths = {'aggressive': thresholds[ia], 'balanced': thresholds[ib], 'conservative': thresholds[ic]}
print(f'Thresholds: agg={ths["aggressive"]:.4f} | bal={ths["balanced"]:.4f} | con={ths["conservative"]:.4f}')

# ---------------------------------------------------------------- December test per operating point
tot_fraud_val = test_df.loc[y_test == 1, 'valor_transacao'].sum()
print('\n=== DECEMBER TEST ===')
for name, th in ths.items():
    yp = (y_prob_test >= th).astype(int)
    cm = confusion_matrix(y_test, yp)
    cap = test_df.loc[(y_test == 1) & (yp == 1), 'valor_transacao'].sum()
    fn_h = test_df.loc[(y_test == 1) & (yp == 0), 'hora']
    fn2021 = fn_h.isin([20, 21]).sum()
    print(f'{name:12s} th={th:.4f} | CM={cm.tolist()} | P={cm[1,1]/(cm[0,1]+cm[1,1]):.3f} '
          f'R={cm[1,1]/(cm[1,1]+cm[1,0]):.3f} | value R${cap:,.0f} ({cap/tot_fraud_val*100:.1f}%) '
          f'| FN 20-21h: {fn2021} of {fn_h.shape[0]}')

# ---------------------------------------------------------------- the finding: FN by hour
print('\n=== RECALL BY HOUR (Dec) @ balanced ===')
th_bal = ths['balanced']
for h in sorted(test_df.hora.unique()):
    g = test_df[test_df.hora == h]
    frauds = int(g.flag_fraude.sum())
    if frauds > 0:
        caught = int(((g.flag_fraude == 1) & (y_prob_test[g.index.values] >= th_bal)).sum())
        print(f'  {h:2d}h: {caught:4d}/{frauds:4d} = {caught/frauds*100:4.0f}%')

fn_mask = (y_test == 1) & (y_prob_test < th_bal)
print('\nFN by hour:')
print(test_df.loc[fn_mask, 'hora'].value_counts().sort_index().to_string())
print(f'\nFN 20-21h: {test_df.loc[fn_mask, "hora"].isin([20,21]).sum()} of {fn_mask.sum()} '
      f'({test_df.loc[fn_mask, "hora"].isin([20,21]).mean()*100:.1f}%)')
print('FN by merchant:')
print(test_df.loc[fn_mask, 'tipo_estabelecimento'].value_counts().to_string())
print('FN by device (1=new):')
print(test_df.loc[fn_mask, 'is_new_device'].value_counts().to_string())

# ---------------------------------------------------------------- cascade rules (full raw dataset)
print('\n=== CASCADE RULES (full 2025 dataset) ===')
full = df.copy()
auto_clear = (~full.is_new_device) & (full.hora.between(8, 17)) & \
             (full.tipo_estabelecimento.isin(['Pharmacy', 'Supermarket', 'Retail']))
print(f'auto-clear  (known device + 8-17h + Pha/Super/Retail): {auto_clear.sum():,} tx '
      f'({auto_clear.sum()/len(full)*100:.1f}%) | fraud {full[auto_clear].flag_fraude.mean()*100:.3f}%')
auto_flag = full.is_new_device & full.hora.isin([22, 23]) & \
            full.tipo_estabelecimento.isin(['Fuel', 'Food & Beverage'])
print(f'auto-flag   (new device + 22-23h + Fuel/F&B): {auto_flag.sum():,} tx '
      f'({auto_flag.sum()/len(full)*100:.1f}%) | fraud {full[auto_flag].flag_fraude.mean()*100:.1f}%')
noite_novo = full.is_new_device & full.hora.isin([22, 23])
print(f'auto-flag+  (new device + 22-23h, any merchant): {noite_novo.sum():,} tx | '
      f'fraud {full[noite_novo].flag_fraude.mean()*100:.1f}%')
