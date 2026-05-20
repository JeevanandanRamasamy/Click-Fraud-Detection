import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

def load_and_prep(path):
    df = pd.read_csv(path)
    return df

def extract_datetime(df, col='timestamp'):
    if col in df.columns:
        dt = pd.to_datetime(df[col], errors='coerce')
        df[col+'_hour'] = dt.dt.hour.fillna(-1).astype(int)
        df[col+'_day'] = dt.dt.day.fillna(-1).astype(int)
        df[col+'_dow'] = dt.dt.dayofweek.fillna(-1).astype(int)
        df[col+'_month'] = dt.dt.month.fillna(-1).astype(int)
        df = df.drop(columns=[col])
    return df

def add_behavioral_features(df):
    eps = 1e-6
    if 'click_duration' in df.columns and 'mouse_movement' in df.columns:
        df['mouse_per_click'] = df['mouse_movement'] / (df['click_duration'] + eps)
    if 'click_duration' in df.columns and 'keystrokes_detected' in df.columns:
        df['keys_per_duration'] = df['keystrokes_detected'] / (df['click_duration'] + eps)
    if 'scroll_depth' in df.columns and 'click_duration' in df.columns:
        df['scroll_per_duration'] = df['scroll_depth'] / (df['click_duration'] + eps)
    if 'mouse_movement' in df.columns and 'keystrokes_detected' in df.columns:
        df['mouse_per_key'] = df['mouse_movement'] / (df['keystrokes_detected'] + eps)
    if 'scroll_depth' in df.columns and 'mouse_movement' in df.columns:
        df['scroll_per_mouse'] = df['scroll_depth'] / (df['mouse_movement'] + eps)
    return df

train = load_and_prep('train_split.csv')
val = load_and_prep('val_split.csv')

target = 'is_fraudulent'
y_train = train[target].astype(int)
y_val = val[target].astype(int)
train = train.drop(columns=[target])
val = val.drop(columns=[target])

for c in ['user_id', 'session_id', 'click_id', 'id']:
    if c in train.columns:
        train = train.drop(columns=[c])
        val = val.drop(columns=[c])

train = extract_datetime(train)
val = extract_datetime(val)

train = add_behavioral_features(train)
val = add_behavioral_features(val)

# Identify object/string columns
cat_cols = [c for c in train.columns if train[c].dtype == 'object']

global_mean = float(y_train.mean())
smoothing = 20

for c in cat_cols:
    train[c] = train[c].astype(str).fillna('NA')
    val[c] = val[c].astype(str).fillna('NA')
    
    freq = train[c].value_counts().to_dict()
    train[c+'_freq'] = train[c].map(freq).fillna(0).astype(float)
    val[c+'_freq'] = val[c].map(freq).fillna(0).astype(float)
    
    tmp = pd.DataFrame({'cat': train[c].values, 'y': y_train.values})
    agg = tmp.groupby('cat')['y'].agg(['mean', 'count'])
    smooth = ((agg['mean'] * agg['count'] + global_mean * smoothing) / (agg['count'] + smoothing)).to_dict()
    
    train[c] = train[c].map(smooth).astype(float)
    val[c] = val[c].map(smooth).fillna(global_mean).astype(float)

# Ensure all columns are numeric
for c in train.columns:
    train[c] = pd.to_numeric(train[c], errors='coerce')
for c in val.columns:
    val[c] = pd.to_numeric(val[c], errors='coerce')

train = train.fillna(-999).astype(float)
val = val.fillna(-999).astype(float)

# Align columns
val = val[train.columns]

model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=64,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
model.fit(train.values, y_train.values)

probs = model.predict_proba(val.values)[:, 1]

W_TN, W_TP, W_FP, W_FN = 1.0, 0.5, 2.0, 1.0

best_score = 0.0
best_threshold = 0.5
best_metrics = (0, 0, 0, 0)

for t in np.arange(0.05, 0.96, 0.01):
    preds = (probs >= t).astype(int)
    cm = confusion_matrix(y_val, preds, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    utility = W_TN*tn + W_TP*tp - W_FP*fp - W_FN*fn
    max_util = W_TN*(tn+fp) + W_TP*(tp+fn)
    score = max(0.0, utility / max_util) if max_util > 0 else 0.0
    if score > best_score:
        best_score = score
        best_threshold = t
        best_metrics = (tn, fp, fn, tp)

# Also try threshold 1.01 (predict all 0)
preds_all_zero = np.zeros_like(y_val)
cm0 = confusion_matrix(y_val, preds_all_zero, labels=[0,1])
tn0, fp0, fn0, tp0 = cm0.ravel()
util0 = W_TN*tn0 + W_TP*tp0 - W_FP*fp0 - W_FN*fn0
max_util0 = W_TN*(tn0+fp0) + W_TP*(tp0+fn0)
score0 = max(0.0, util0 / max_util0) if max_util0 > 0 else 0.0
if score0 > best_score:
    best_score = score0
    best_threshold = 1.01
    best_metrics = (tn0, fp0, fn0, tp0)

tn, fp, fn, tp = best_metrics
precision = tp / (tp+fp) if (tp+fp) > 0 else 0.0
recall = tp / (tp+fn) if (tp+fn) > 0 else 0.0
tnr = tn / (tn+fp) if (tn+fp) > 0 else 0.0
fpr = fp / (tn+fp) if (tn+fp) > 0 else 0.0

print(f"Best Threshold: {best_threshold:.3f}")
print(f"Precision: {precision:.4f}")
print(f"Recall (TPR): {recall:.4f}")
print(f"Specificity (TNR): {tnr:.4f}")
print(f"False Positive Rate (FPR): {fpr:.4f}")
print(f"Confusion Matrix:")
print(f"  TN={tn}  FP={fp}")
print(f"  FN={fn}  TP={tp}")
print(f"Validation Score: {best_score}")