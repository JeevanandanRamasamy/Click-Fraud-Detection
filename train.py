import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.ensemble import GradientBoostingClassifier
import lightgbm as lgb

train = pd.read_csv('train_split.csv')
val = pd.read_csv('val_split.csv')

TARGET = 'is_fraudulent'
DROP_COLS = ['ip_address', 'referrer_url', 'page_url']

def preprocess(df):
    df = df.copy()
    for c in DROP_COLS:
        if c in df.columns:
            df = df.drop(columns=[c])
    if 'timestamp' in df.columns:
        ts = pd.to_datetime(df['timestamp'], errors='coerce')
        df['ts_hour'] = ts.dt.hour.fillna(-1).astype(int)
        df['ts_day'] = ts.dt.day.fillna(-1).astype(int)
        df['ts_dow'] = ts.dt.dayofweek.fillna(-1).astype(int)
        df['ts_month'] = ts.dt.month.fillna(-1).astype(int)
        df['ts_is_night'] = ((ts.dt.hour < 6) | (ts.dt.hour > 22)).fillna(False).astype(int)
        df = df.drop(columns=['timestamp'])
    return df

train = preprocess(train)
val = preprocess(val)

y_train = train[TARGET].astype(int)
y_val = val[TARGET].astype(int)
X_train = train.drop(columns=[TARGET])
X_val = val.drop(columns=[TARGET])

cat_cols = [c for c in X_train.columns if X_train[c].dtype == 'object']
num_cols = [c for c in X_train.columns if c not in cat_cols]

# Fill NaNs
for c in cat_cols:
    X_train[c] = X_train[c].fillna('missing').astype(str)
    X_val[c] = X_val[c].fillna('missing').astype(str)

for c in num_cols:
    X_train[c] = pd.to_numeric(X_train[c], errors='coerce')
    X_val[c] = pd.to_numeric(X_val[c], errors='coerce')
    median = X_train[c].median()
    if pd.isna(median):
        median = 0
    X_train[c] = X_train[c].fillna(median)
    X_val[c] = X_val[c].fillna(median)

# Feature engineering: behavioral interactions
def add_interactions(df):
    if 'click_duration' in df.columns and 'scroll_depth' in df.columns:
        df['click_per_scroll'] = df['click_duration'] / (df['scroll_depth'] + 1e-5)
    if 'mouse_movement' in df.columns and 'click_duration' in df.columns:
        df['mouse_per_click'] = df['mouse_movement'] / (df['click_duration'] + 1e-5)
    if 'keystrokes_detected' in df.columns and 'click_duration' in df.columns:
        df['keys_per_click'] = df['keystrokes_detected'] / (df['click_duration'] + 1e-5)
    if 'mouse_movement' in df.columns and 'scroll_depth' in df.columns:
        df['mouse_per_scroll'] = df['mouse_movement'] / (df['scroll_depth'] + 1e-5)
    return df

X_train = add_interactions(X_train)
X_val = add_interactions(X_val)

# Native categorical support
for c in cat_cols:
    X_train[c] = X_train[c].astype('category')
    # align categories
    X_val[c] = pd.Categorical(X_val[c], categories=X_train[c].cat.categories)

# Model 1: LightGBM with category dtype
lgbm = lgb.LGBMClassifier(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=40,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.85,
    reg_alpha=0.2,
    reg_lambda=0.2,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
lgbm.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(40, verbose=False)])
proba_lgbm = lgbm.predict_proba(X_val)[:, 1]

# Model 2: GradientBoosting (needs numeric) - encode categories as codes
X_train_num = X_train.copy()
X_val_num = X_val.copy()
for c in cat_cols:
    X_train_num[c] = X_train_num[c].cat.codes
    X_val_num[c] = X_val_num[c].cat.codes

gbm = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    min_samples_leaf=30,
    subsample=0.9,
    random_state=42,
)
gbm.fit(X_train_num, y_train)
proba_gbm = gbm.predict_proba(X_val_num)[:, 1]

# Ensemble
val_proba = 0.65 * proba_lgbm + 0.35 * proba_gbm

# Threshold tuning
best_thr = 0.5
best_f1 = -1
for thr in np.linspace(0.01, 0.99, 491):
    preds = (val_proba >= thr).astype(int)
    f1 = f1_score(y_val, preds, zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_thr = thr

# Also check LGBM-only and GBM-only thresholds in case ensemble hurts
for name, proba in [('lgbm', proba_lgbm), ('gbm', proba_gbm)]:
    for thr in np.linspace(0.01, 0.99, 491):
        preds = (proba >= thr).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
            val_proba = proba

final_preds = (val_proba >= best_thr).astype(int)

cm = confusion_matrix(y_val, final_preds)
tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
precision = precision_score(y_val, final_preds, zero_division=0)
recall = recall_score(y_val, final_preds, zero_division=0)
tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
fpr = fp / (tn + fp) if (tn + fp) > 0 else 0
f1 = f1_score(y_val, final_preds, zero_division=0)

print("=" * 60)
print("Validation Evaluation Report")
print("=" * 60)
print(f"Best threshold: {best_thr:.4f}")
print(f"Confusion Matrix:")
print(f"  TN={tn}  FP={fp}")
print(f"  FN={fn}  TP={tp}")
print(f"Precision:           {precision:.4f}")
print(f"Recall (TPR):        {recall:.4f}")
print(f"Specificity (TNR):   {tnr:.4f}")
print(f"False Positive Rate: {fpr:.4f}")
print()
print(classification_report(y_val, final_preds, zero_division=0))
print(f"Validation F1 Score: {f1}")