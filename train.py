import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

# ── 1. Load data ──────────────────────────────────────────────────────────────
train_df = pd.read_csv("train_split.csv")
val_df   = pd.read_csv("val_split.csv")

target = "is_fraudulent"

# ── 2. Feature engineering ────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    
    # Parse timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["hour"]         = df["timestamp"].dt.hour
    df["day_of_week"]  = df["timestamp"].dt.dayofweek
    df["day_of_month"] = df["timestamp"].dt.day
    df["month"]        = df["timestamp"].dt.month
    df.drop(columns=["timestamp"], inplace=True)
    
    return df

train_df = engineer_features(train_df)
val_df   = engineer_features(val_df)

# ── 3. Drop ID-like columns ───────────────────────────────────────────────────
drop_cols = [c for c in ["id", "session_id", "user_id", "click_id"] if c in train_df.columns]
train_df.drop(columns=drop_cols, inplace=True)
val_df.drop(columns=drop_cols, inplace=True)

# ── 4. Encode ALL remaining object/string columns ─────────────────────────────
object_cols = train_df.select_dtypes(include=["object", "string"]).columns.tolist()
# Remove target from this list just in case
object_cols = [c for c in object_cols if c != target]

print(f"Encoding object columns: {object_cols}")

for col in object_cols:
    n_unique_train = train_df[col].nunique()
    
    # Drop extremely high-cardinality columns that are essentially unique IDs
    # (e.g., ip_address, referrer_url, page_url with > 95% unique values)
    cardinality_ratio = n_unique_train / len(train_df)
    if cardinality_ratio > 0.95:
        print(f"  Dropping high-cardinality column: {col} ({n_unique_train} unique, ratio={cardinality_ratio:.2f})")
        train_df.drop(columns=[col], inplace=True)
        val_df.drop(columns=[col], inplace=True)
        continue
    
    # Label encode
    le = LabelEncoder()
    combined = pd.concat([train_df[col].astype(str), val_df[col].astype(str)])
    le.fit(combined)
    train_df[col] = le.transform(train_df[col].astype(str))
    val_df[col]   = le.transform(val_df[col].astype(str))
    print(f"  Label-encoded: {col} ({n_unique_train} unique)")

# ── 5. Final safety check: drop any leftover non-numeric columns ──────────────
non_numeric = train_df.select_dtypes(exclude=["number", "bool"]).columns.tolist()
non_numeric = [c for c in non_numeric if c != target]
if non_numeric:
    print(f"Dropping remaining non-numeric columns: {non_numeric}")
    train_df.drop(columns=non_numeric, inplace=True)
    val_df.drop(columns=non_numeric, inplace=True)

# ── 6. Split features / target ────────────────────────────────────────────────
X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_val = val_df.drop(columns=[target])
y_val = val_df[target]

print(f"Training shape: {X_train.shape}, Val shape: {X_val.shape}")
print(f"Features: {list(X_train.columns)}")

# ── 7. Train LightGBM ─────────────────────────────────────────────────────────
model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    class_weight="balanced",   # handle class imbalance
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
)

# ── 8. Predict & evaluate ─────────────────────────────────────────────────────
y_pred_proba = model.predict_proba(X_val)[:, 1]

# Tune threshold to maximise F1 on validation
best_f1, best_thresh = 0.0, 0.5
for thresh in np.arange(0.1, 0.9, 0.01):
    preds = (y_pred_proba >= thresh).astype(int)
    f1 = f1_score(y_val, preds, zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = thresh

y_pred = (y_pred_proba >= best_thresh).astype(int)
val_f1 = f1_score(y_val, y_pred, zero_division=0)

print(f"Best threshold: {best_thresh:.2f}")
print(f"Validation F1 Score: {val_f1:.4f}")