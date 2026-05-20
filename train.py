import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

train = pd.read_csv('train_split.csv')
val = pd.read_csv('val_split.csv')

target = 'is_fraudulent'

def add_features(df):
    df = df.copy()
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['hour'] = df['timestamp'].dt.hour.fillna(-1).astype(float)
        df['dayofweek'] = df['timestamp'].dt.dayofweek.fillna(-1).astype(float)
        df['day'] = df['timestamp'].dt.day.fillna(-1).astype(float)
        df['month'] = df['timestamp'].dt.month.fillna(-1).astype(float)
        df = df.drop(columns=['timestamp'])
    if 'click_duration' in df.columns and 'mouse_movement' in df.columns:
        df['mouse_per_click'] = df['mouse_movement'] / (df['click_duration'].abs() + 1)
    if 'scroll_depth' in df.columns and 'click_duration' in df.columns:
        df['scroll_per_click'] = df['scroll_depth'] / (df['click_duration'].abs() + 1)
    if 'keystrokes_detected' in df.columns and 'click_duration' in df.columns:
        df['keys_per_click'] = df['keystrokes_detected'] / (df['click_duration'].abs() + 1)
    if 'mouse_movement' in df.columns and 'scroll_depth' in df.columns:
        df['mouse_per_scroll'] = df['mouse_movement'] / (df['scroll_depth'].abs() + 1)
    if 'keystrokes_detected' in df.columns and 'mouse_movement' in df.columns:
        df['keys_per_mouse'] = df['keystrokes_detected'] / (df['mouse_movement'].abs() + 1)
    return df

train = add_features(train)
val = add_features(val)

y_train = train[target].values
y_val = val[target].values
X_train = train.drop(columns=[target])
X_val = val.drop(columns=[target])

# Identify object columns
cat_cols = [c for c in X_train.columns if X_train[c].dtype == 'object']

global_mean = float(y_train.mean())
smoothing = 20.0

for c in cat_cols:
    X_train[c] = X_train[c].astype(str)
    X_val[c] = X_val[c].astype(str)
    agg = pd.DataFrame({'c': X_train[c], 'y': y_train}).groupby('c')['y'].agg(['mean', 'count'])
    smooth = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)
    freq = X_train[c].value_counts()
    X_train[c + '_te'] = X_train[c].map(smooth).fillna(global_mean).astype(float)
    X_val[c + '_te'] = X_val[c].map(smooth).fillna(global_mean).astype(float)
    X_train[c + '_freq'] = X_train[c].map(freq).fillna(0).astype(float)
    X_val[c + '_freq'] = X_val[c].map(freq).fillna(0).astype(float)
    X_train = X_train.drop(columns=[c])
    X_val = X_val.drop(columns=[c])

# Ensure all columns are numeric
for c in X_train.columns:
    X_train[c] = pd.to_numeric(X_train[c], errors='coerce')
    X_val[c] = pd.to_numeric(X_val[c], errors='coerce')

X_train = X_train.fillna(-999).astype(float)
X_val = X_val.fillna(-999).astype(float)

model = lgb.LGBMClassifier(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.9,
    colsample_bytree=0.9,
    scale_pos_weight=4.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
model.fit(X_train, y_train)

probs = model.predict_proba(X_val)[:, 1]

W_TN, W_TP, W_FP, W_FN = 1.0, 5.0, 5.0, 1.0

best_score = 0.0
best_thresh = 0.5
best_cm = (0, 0, 0, 0)

for thresh in np.arange(0.10, 0.91, 0.01):
    y_pred = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    if tp == 0:
        custom_score = 0.0
    else:
        utility = (W_TN * tn) + (W_TP * tp) - (W_FP * fp) - (W_FN * fn)
        max_possible_utility = (W_TN * (tn + fp)) + (W_TP * (tp + fn))
        custom_score = max(0.0, utility / max_possible_utility)
    if custom_score > best_score:
        best_score = custom_score
        best_thresh = thresh
        best_cm = (tn, fp, fn, tp)

tn, fp, fn, tp = best_cm
precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

print(f"Best threshold: {best_thresh:.2f}")
print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"Precision: {precision:.4f}")
print(f"Recall (TPR): {recall:.4f}")
print(f"Specificity (TNR): {tnr:.4f}")
print(f"False Positive Rate (FPR): {fpr:.4f}")
print(f"Validation Score: {best_score}")