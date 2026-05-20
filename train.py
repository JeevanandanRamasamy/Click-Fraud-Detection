import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.ensemble import GradientBoostingClassifier
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Load data
train = pd.read_csv('train_split.csv')
val = pd.read_csv('val_split.csv')

TARGET = 'is_fraudulent'

def preprocess(df):
    df = df.copy()
    # Datetime features
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['hour'] = df['timestamp'].dt.hour.fillna(-1)
        df['dayofweek'] = df['timestamp'].dt.dayofweek.fillna(-1)
        df['day'] = df['timestamp'].dt.day.fillna(-1)
        df['minute'] = df['timestamp'].dt.minute.fillna(-1)
        df = df.drop(columns=['timestamp'])
    return df

train = preprocess(train)
val = preprocess(val)

y_train = train[TARGET].astype(int)
y_val = val[TARGET].astype(int)
X_train = train.drop(columns=[TARGET])
X_val = val.drop(columns=[TARGET])

# Identify categorical columns
cat_cols = [c for c in X_train.columns if X_train[c].dtype == 'object']
num_cols = [c for c in X_train.columns if c not in cat_cols]

# Fill numerics
for c in num_cols:
    X_train[c] = pd.to_numeric(X_train[c], errors='coerce')
    X_val[c] = pd.to_numeric(X_val[c], errors='coerce')
    med = X_train[c].median()
    X_train[c] = X_train[c].fillna(med)
    X_val[c] = X_val[c].fillna(med)

# Fill cats
for c in cat_cols:
    X_train[c] = X_train[c].fillna('missing').astype(str)
    X_val[c] = X_val[c].fillna('missing').astype(str)

# Target encoding with smoothing + frequency encoding
global_mean = y_train.mean()
smoothing = 20

for c in cat_cols:
    agg = y_train.groupby(X_train[c]).agg(['mean', 'count'])
    counts = agg['count']
    means = agg['mean']
    smooth = (counts * means + smoothing * global_mean) / (counts + smoothing)
    X_train[c + '_te'] = X_train[c].map(smooth).fillna(global_mean)
    X_val[c + '_te'] = X_val[c].map(smooth).fillna(global_mean)
    
    freq = X_train[c].value_counts(normalize=True)
    X_train[c + '_fe'] = X_train[c].map(freq).fillna(0)
    X_val[c + '_fe'] = X_val[c].map(freq).fillna(0)

# Drop original cat
X_train = X_train.drop(columns=cat_cols)
X_val = X_val.drop(columns=cat_cols)

# Behavioral ratios
def add_ratios(df):
    df = df.copy()
    if 'click_duration' in df.columns and 'mouse_movement' in df.columns:
        df['mouse_per_click'] = df['mouse_movement'] / (df['click_duration'] + 1)
    if 'keystrokes_detected' in df.columns and 'click_duration' in df.columns:
        df['keys_per_click'] = df['keystrokes_detected'] / (df['click_duration'] + 1)
    if 'scroll_depth' in df.columns and 'click_duration' in df.columns:
        df['scroll_per_time'] = df['scroll_depth'] / (df['click_duration'] + 1)
    if 'mouse_movement' in df.columns and 'keystrokes_detected' in df.columns:
        df['mouse_per_key'] = df['mouse_movement'] / (df['keystrokes_detected'] + 1)
    return df

X_train = add_ratios(X_train)
X_val = add_ratios(X_val)

# Model
model = lgb.LGBMClassifier(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=64,
    min_child_samples=20,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
model.fit(X_train, y_train)

probs = model.predict_proba(X_val)[:, 1]

# Threshold sweep
W_TN, W_TP, W_FP, W_FN = 1.0, 5.0, 5.0, 1.0
best_score = -1
best_thr = 0.5
best_cm = None

for thr in np.arange(0.10, 0.901, 0.01):
    pred = (probs >= thr).astype(int)
    cm = confusion_matrix(y_val, pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    utility = W_TN*tn + W_TP*tp - W_FP*fp - W_FN*fn
    max_u = W_TN*(tn+fp) + W_TP*(tp+fn)
    score = max(0.0, utility / max_u) if max_u > 0 else 0.0
    if score > best_score:
        best_score = score
        best_thr = thr
        best_cm = (tn, fp, fn, tp)

tn, fp, fn, tp = best_cm
precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0

print(f"Best Threshold: {best_thr:.3f}")
print(f"Confusion Matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
print(f"Precision: {precision:.4f}")
print(f"Recall (TPR): {recall:.4f}")
print(f"Specificity (TNR): {tnr:.4f}")
print(f"False Positive Rate (FPR): {fpr:.4f}")
print(f"Validation Score: {best_score}")