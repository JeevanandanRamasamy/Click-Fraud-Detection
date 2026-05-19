import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
from sklearn.preprocessing import TargetEncoder
import lightgbm as lgb
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train_split.csv')
val_df = pd.read_csv('val_split.csv')

target = 'is_fraudulent'

def preprocess(df, is_train=True):
    df = df.copy()
    # Parse timestamp and extract features
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['day_of_month'] = df['timestamp'].dt.day
    df['month'] = df['timestamp'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)

    # Ratio / interaction features
    df['mouse_per_duration'] = df['mouse_movement'] / (df['click_duration'] + 1e-9)
    df['scroll_per_duration'] = df['scroll_depth'] / (df['click_duration'] + 1e-9)
    df['keystroke_per_duration'] = df['keystrokes_detected'] / (df['click_duration'] + 1e-9)
    df['mouse_scroll_ratio'] = df['mouse_movement'] / (df['scroll_depth'] + 1e-9)
    df['total_activity'] = df['mouse_movement'] + df['scroll_depth'] + df['keystrokes_detected']
    df['activity_per_duration'] = df['total_activity'] / (df['click_duration'] + 1e-9)

    # Zero-activity flags (bots often have zero values)
    df['zero_mouse'] = (df['mouse_movement'] == 0).astype(int)
    df['zero_scroll'] = (df['scroll_depth'] == 0).astype(int)
    df['zero_keystrokes'] = (df['keystrokes_detected'] == 0).astype(int)
    df['zero_activity_count'] = df['zero_mouse'] + df['zero_scroll'] + df['zero_keystrokes']
    df['all_zeros'] = (df['zero_activity_count'] == 3).astype(int)

    # Low duration flag
    df['very_short_click'] = (df['click_duration'] < 0.1).astype(int)

    return df

train_df = preprocess(train_df)
val_df = preprocess(val_df)

# Define feature columns
categorical_cols = ['device_type', 'browser', 'operating_system', 'device_ip_reputation']
numeric_cols = [
    'click_duration', 'scroll_depth', 'mouse_movement', 'keystrokes_detected',
    'hour', 'day_of_week', 'day_of_month', 'month',
    'is_weekend', 'is_night', 'is_business_hours',
    'mouse_per_duration', 'scroll_per_duration', 'keystroke_per_duration',
    'mouse_scroll_ratio', 'total_activity', 'activity_per_duration',
    'zero_mouse', 'zero_scroll', 'zero_keystrokes', 'zero_activity_count',
    'all_zeros', 'very_short_click'
]

X_train = train_df[categorical_cols + numeric_cols]
y_train = train_df[target]
X_val = val_df[categorical_cols + numeric_cols]
y_val = val_df[target]

# Class weight ratio
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos if pos > 0 else 1.0
print(f"Class distribution - Negative: {neg}, Positive: {pos}, ratio: {scale_pos_weight:.2f}")

# ── Model 1: LightGBM with TargetEncoder ─────────────────────────────────────
te = TargetEncoder(target_type='binary', smooth='auto', random_state=42)
X_train_te = X_train.copy()
X_val_te = X_val.copy()
X_train_te[categorical_cols] = te.fit_transform(X_train[categorical_cols], y_train)
X_val_te[categorical_cols] = te.transform(X_val[categorical_cols])

lgb_model = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=15,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
lgb_model.fit(
    X_train_te, y_train,
    eval_set=[(X_val_te, y_val)],
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
)
lgb_prob = lgb_model.predict_proba(X_val_te)[:, 1]
print(f"LGB best iteration: {lgb_model.best_iteration_}")

# ── Model 2: XGBoost with TargetEncoder ──────────────────────────────────────
xgb_model = xgb.XGBClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric='logloss',
    early_stopping_rounds=50,
    verbosity=0
)
xgb_model.fit(
    X_train_te, y_train,
    eval_set=[(X_val_te, y_val)],
    verbose=False
)
xgb_prob = xgb_model.predict_proba(X_val_te)[:, 1]
print(f"XGB best iteration: {xgb_model.best_iteration}")

# ── Model 3: LightGBM with OHE ───────────────────────────────────────────────
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_train_cat = ohe.fit_transform(X_train[categorical_cols])
X_val_cat = ohe.transform(X_val[categorical_cols])
X_train_ohe = np.hstack([X_train_cat, X_train[numeric_cols].values])
X_val_ohe = np.hstack([X_val_cat, X_val[numeric_cols].values])

lgb_ohe_model = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.05,
    reg_lambda=0.05,
    scale_pos_weight=scale_pos_weight,
    random_state=123,
    n_jobs=-1,
    verbose=-1
)
lgb_ohe_model.fit(
    X_train_ohe, y_train,
    eval_set=[(X_val_ohe, y_val)],
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
)
lgb_ohe_prob = lgb_ohe_model.predict_proba(X_val_ohe)[:, 1]
print(f"LGB-OHE best iteration: {lgb_ohe_model.best_iteration_}")

# ── Blend probabilities ───────────────────────────────────────────────────────
# Try different blend weights
best_f1 = 0
best_blend = (0.5, 0.3, 0.2)
for w1 in np.arange(0.2, 0.7, 0.1):
    for w2 in np.arange(0.1, 0.5, 0.1):
        w3 = 1.0 - w1 - w2
        if w3 < 0.05:
            continue
        blend = w1 * lgb_prob + w2 * xgb_prob + w3 * lgb_ohe_prob
        for threshold in np.arange(0.1, 0.9, 0.02):
            y_pred = (blend >= threshold).astype(int)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_blend = (w1, w2, w3)
                best_threshold = threshold

print(f"Best blend weights: LGB={best_blend[0]:.1f}, XGB={best_blend[1]:.1f}, LGB-OHE={best_blend[2]:.2f}")
print(f"Best threshold: {best_threshold:.2f}")
print(f"Validation F1 Score: {best_f1:.4f}")