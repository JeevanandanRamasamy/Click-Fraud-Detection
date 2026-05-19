import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score
from sklearn.compose import ColumnTransformer
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train_split.csv')
val_df   = pd.read_csv('val_split.csv')

# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df):
    df = df.copy()
    # Parse timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['hour']         = df['timestamp'].dt.hour
    df['day_of_week']  = df['timestamp'].dt.dayofweek
    df['day_of_month'] = df['timestamp'].dt.day
    df['month']        = df['timestamp'].dt.month
    df['minute']       = df['timestamp'].dt.minute
    df = df.drop(columns=['timestamp'], errors='ignore')
    return df

train_df = engineer_features(train_df)
val_df   = engineer_features(val_df)

# ── Inspect columns ───────────────────────────────────────────────────────────

TARGET = 'is_fraudulent'

X_train = train_df.drop(columns=[TARGET], errors='ignore')
y_train = train_df[TARGET]

X_val = val_df.drop(columns=[TARGET], errors='ignore')
y_val = val_df[TARGET]

# Print column dtypes to understand what we have
print("Column dtypes:")
print(X_train.dtypes)
print("\nSample string columns:")
str_cols = X_train.select_dtypes(include=['object']).columns.tolist()
print(str_cols)
for col in str_cols:
    print(f"  {col}: {X_train[col].nunique()} unique values | sample: {X_train[col].iloc[0]}")

# ── Column Classification ─────────────────────────────────────────────────────

# Known high-cardinality columns to drop (IPs, user IDs, session IDs, etc.)
HIGH_CARDINALITY_THRESHOLD = 500  # drop object cols with too many unique values

string_cols = X_train.select_dtypes(include=['object']).columns.tolist()

low_card_cat_cols = []
high_card_drop_cols = []

for col in string_cols:
    n_unique = X_train[col].nunique()
    if n_unique > HIGH_CARDINALITY_THRESHOLD:
        high_card_drop_cols.append(col)
        print(f"Dropping high-cardinality column: {col} ({n_unique} unique values)")
    else:
        low_card_cat_cols.append(col)

# Drop high-cardinality string columns from both sets
X_train = X_train.drop(columns=high_card_drop_cols, errors='ignore')
X_val   = X_val.drop(columns=high_card_drop_cols, errors='ignore')

# Now re-identify numeric and categorical columns
numeric_cols     = X_train.select_dtypes(exclude=['object']).columns.tolist()
categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()

print(f"\nNumeric cols ({len(numeric_cols)}): {numeric_cols}")
print(f"Categorical cols ({len(categorical_cols)}): {categorical_cols}")

# ── Preprocessing ─────────────────────────────────────────────────────────────

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc   = preprocessor.transform(X_val)

# ── Model: LightGBM ───────────────────────────────────────────────────────────

model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    is_unbalance=True,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

model.fit(
    X_train_proc, y_train,
    eval_set=[(X_val_proc, y_val)],
    callbacks=[
        lgb.early_stopping(50, verbose=False),
        lgb.log_evaluation(period=-1),
    ],
)

# ── Threshold Tuning ──────────────────────────────────────────────────────────

val_probs = model.predict_proba(X_val_proc)[:, 1]

best_f1     = 0.0
best_thresh = 0.5

for thresh in np.linspace(0.01, 0.99, 199):
    preds = (val_probs >= thresh).astype(int)
    score = f1_score(y_val, preds, zero_division=0)
    if score > best_f1:
        best_f1     = score
        best_thresh = thresh

print(f"Best threshold: {best_thresh:.3f}")
print(f"Validation F1 Score: {best_f1:.4f}")