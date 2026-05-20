import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import TargetEncoder
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

train = pd.read_csv('train_split.csv')
val = pd.read_csv('val_split.csv')

TARGET = 'is_fraudulent'

def preprocess(df):
    df = df.copy()
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['hour'] = df['timestamp'].dt.hour.fillna(0).astype(int)
        df['dayofweek'] = df['timestamp'].dt.dayofweek.fillna(0).astype(int)
        df['day'] = df['timestamp'].dt.day.fillna(0).astype(int)
        df['minute'] = df['timestamp'].dt.minute.fillna(0).astype(int)
        df['is_night'] = ((df['hour'] < 6) | (df['hour'] > 22)).astype(int)
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        df = df.drop(columns=['timestamp'])
    
    for a, b, name in [
        ('mouse_movement', 'click_duration', 'mouse_per_dur'),
        ('keystrokes_detected', 'click_duration', 'keys_per_dur'),
        ('scroll_depth', 'click_duration', 'scroll_per_dur'),
        ('mouse_movement', 'keystrokes_detected', 'mouse_per_key'),
        ('scroll_depth', 'mouse_movement', 'scroll_per_mouse'),
    ]:
        if a in df.columns and b in df.columns:
            df[name] = df[a].astype(float) / (df[b].astype(float) + 1e-5)
    
    if 'mouse_movement' in df.columns and 'keystrokes_detected' in df.columns:
        df['total_activity'] = df['mouse_movement'].astype(float) + df['keystrokes_detected'].astype(float)
        df['no_activity'] = ((df['mouse_movement'] == 0) & (df['keystrokes_detected'] == 0)).astype(int)
    if 'click_duration' in df.columns:
        df['very_short_click'] = (df['click_duration'].astype(float) < 0.5).astype(int)
        df['log_click_dur'] = np.log1p(df['click_duration'].astype(float).clip(lower=0))
    if 'scroll_depth' in df.columns:
        df['no_scroll'] = (df['scroll_depth'].astype(float) == 0).astype(int)
        df['full_scroll'] = (df['scroll_depth'].astype(float) >= 0.95).astype(int)
    return df

train = preprocess(train)
val = preprocess(val)

# GroupBy aggregations from train only
num_agg_cols = [c for c in ['click_duration', 'scroll_depth', 'mouse_movement', 'keystrokes_detected'] if c in train.columns]
group_cols = [c for c in ['ip_address', 'referrer_url', 'page_url', 'device_type', 'browser'] if c in train.columns]

for g in group_cols:
    for n in num_agg_cols:
        agg = train.groupby(g)[n].agg(['mean', 'std', 'count', 'min', 'max']).reset_index()
        agg.columns = [g, f'{g}_{n}_mean', f'{g}_{n}_std', f'{g}_{n}_count', f'{g}_{n}_min', f'{g}_{n}_max']
        train = train.merge(agg, on=g, how='left')
        val = val.merge(agg, on=g, how='left')

# Cross-group counts
if 'ip_address' in train.columns and 'page_url' in train.columns:
    cross = train.groupby('ip_address')['page_url'].nunique().reset_index()
    cross.columns = ['ip_address', 'ip_unique_pages']
    train = train.merge(cross, on='ip_address', how='left')
    val = val.merge(cross, on='ip_address', how='left')

y_train = train[TARGET].values
y_val = val[TARGET].values
X_train = train.drop(columns=[TARGET])
X_val = val.drop(columns=[TARGET])

cat_cols = [c for c in X_train.columns if X_train[c].dtype == 'object']

# Frequency encoding features
for c in cat_cols:
    freq = X_train[c].value_counts().to_dict()
    X_train[c + '_freq'] = X_train[c].map(freq).fillna(0).astype(float)
    X_val[c + '_freq'] = X_val[c].map(freq).fillna(0).astype(float)

for c in cat_cols:
    X_train[c] = X_train[c].fillna('missing').astype(str)
    X_val[c] = X_val[c].fillna('missing').astype(str)

# Target encode
for c in cat_cols:
    te = TargetEncoder(smooth='auto', target_type='binary', random_state=42, cv=5)
    enc_train = te.fit_transform(X_train[[c]], y_train)
    enc_val = te.transform(X_val[[c]])
    X_train[c] = enc_train[:, 0].astype(float)
    X_val[c] = enc_val[:, 0].astype(float)

for c in X_train.columns:
    X_train[c] = pd.to_numeric(X_train[c], errors='coerce')
    X_val[c] = pd.to_numeric(X_val[c], errors='coerce')

X_train = X_train.fillna(0).astype(float)
X_val = X_val.fillna(0).astype(float)
X_val = X_val[X_train.columns]

model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.04,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=15,
    reg_alpha=0.1,
    reg_lambda=0.1,
    scale_pos_weight=3.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
model.fit(X_train.values, y_train)

probs = model.predict_proba(X_val.values)[:, 1]

print(f"Prob stats: min={probs.min():.4f}, max={probs.max():.4f}, mean={probs.mean():.4f}")

W_TN, W_TP, W_FP, W_FN = 1.0, 5.0, 5.0, 1.0

best_score = -1
best_thr = 0.5
best_cm = None

for thr in np.arange(0.10, 0.9001, 0.005):
    pred = (probs >= thr).astype(int)
    cm = confusion_matrix(y_val, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    if tp == 0:
        score = 0.0
    else:
        utility = W_TN * tn + W_TP * tp - W_FP * fp - W_FN * fn
        max_util = W_TN * (tn + fp) + W_TP * (tp + fn)
        score = max(0.0, utility / max_util)
    if score > best_score:
        best_score = score
        best_thr = thr
        best_cm = (tn, fp, fn, tp)

tn, fp, fn, tp = best_cm
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
fpr = fp / (tn + fp) if (tn + fp) > 0 else 0

print(f"Best Threshold: {best_thr:.3f}")
print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"Precision: {precision:.4f}")
print(f"Recall (TPR): {recall:.4f}")
print(f"Specificity (TNR): {tnr:.4f}")
print(f"False Positive Rate (FPR): {fpr:.4f}")
print(f"Validation Score: {best_score}")