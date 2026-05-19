import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load data ──────────────────────────────────────────────────────────────
train_df = pd.read_csv('train_split.csv')
val_df   = pd.read_csv('val_split.csv')

target = 'is_fraudulent'

# ── 2. Feature Engineering ────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    
    # Parse timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['hour']          = df['timestamp'].dt.hour
    df['day_of_week']   = df['timestamp'].dt.dayofweek
    df['day_of_month']  = df['timestamp'].dt.day
    df['month']         = df['timestamp'].dt.month
    df['is_weekend']    = (df['day_of_week'] >= 5).astype(int)
    df['is_night']      = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    
    # Drop original timestamp
    df = df.drop(columns=['timestamp'], errors='ignore')
    
    return df

train_df = engineer_features(train_df)
val_df   = engineer_features(val_df)

# ── 3. Define feature sets ────────────────────────────────────────────────────
# Drop target and any ID-like columns
drop_cols = [target]

X_train = train_df.drop(columns=drop_cols, errors='ignore')
y_train = train_df[target]

X_val = val_df.drop(columns=drop_cols, errors='ignore')
y_val = val_df[target]

# Identify column types
categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
numeric_cols     = X_train.select_dtypes(include=['number']).columns.tolist()

print(f"Categorical columns: {categorical_cols}")
print(f"Numeric columns: {numeric_cols}")
print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")
print(f"Fraud rate (train): {y_train.mean():.4f}")
print(f"Fraud rate (val):   {y_val.mean():.4f}")

# ── 4. Preprocessing ──────────────────────────────────────────────────────────
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', ohe, categorical_cols),
    ],
    remainder='drop'
)

# ── 5. Compute class weight ───────────────────────────────────────────────────
fraud_rate = y_train.mean()
scale_pos_weight = (1 - fraud_rate) / fraud_rate
print(f"scale_pos_weight: {scale_pos_weight:.2f}")

# ── 6. Build Pipeline ─────────────────────────────────────────────────────────
lgbm_model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', lgbm_model),
])

# ── 7. Train ──────────────────────────────────────────────────────────────────
pipeline.fit(X_train, y_train)

# ── 8. Threshold Optimization for F1 ─────────────────────────────────────────
val_probs = pipeline.predict_proba(X_val)[:, 1]

best_f1        = 0.0
best_threshold = 0.5

for threshold in np.arange(0.1, 0.9, 0.01):
    preds = (val_probs >= threshold).astype(int)
    f1    = f1_score(y_val, preds, zero_division=0)
    if f1 > best_f1:
        best_f1        = f1
        best_threshold = threshold

print(f"Best threshold: {best_threshold:.2f}")

# Final prediction with best threshold
val_preds = (val_probs >= best_threshold).astype(int)
final_f1  = f1_score(y_val, val_preds)

print(f"Validation F1 Score: {final_f1:.4f}")