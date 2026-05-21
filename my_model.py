import pandas as pd
import numpy as np
 
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    precision_recall_curve,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
 
# ──────────────────────────────────────────────
# 1. LOAD PRE-SPLIT DATA
# ──────────────────────────────────────────────
TRAIN_PATH = "train_split.csv"
VAL_PATH   = "val_split.csv"
TEST_PATH  = "test_split.csv"
 
train_df = pd.read_csv(TRAIN_PATH)
val_df   = pd.read_csv(VAL_PATH)
test_df  = pd.read_csv(TEST_PATH)
 
print(f"Train : {len(train_df):>6} rows  |  fraud rate: {train_df['is_fraudulent'].mean():.2%}")
print(f"Val   : {len(val_df):>6} rows  |  fraud rate: {val_df['is_fraudulent'].mean():.2%}")
print(f"Test  : {len(test_df):>6} rows  |  fraud rate: {test_df['is_fraudulent'].mean():.2%}")
 
# ──────────────────────────────────────────────
# 2. FEATURE ENGINEERING  (applied to all splits)
# ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
 
    df["timestamp"]   = pd.to_datetime(df["timestamp"])
    df["hour"]        = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"]    = df["hour"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
 
    def extract_tld(url: str) -> str:
        try:
            host  = str(url).split("/")[2]
            parts = host.split(".")
            return ".".join(parts[-2:]) if len(parts) >= 2 else host
        except Exception:
            return "unknown"
 
    df["referrer_tld"] = df["referrer_url"].fillna("").apply(extract_tld)
    df["page_tld"]     = df["page_url"].fillna("").apply(extract_tld)
 
    rep_map = {"Good": 0, "Neutral": 1, "Suspicious": 2, "Bad": 3}
    df["ip_rep_score"] = df["device_ip_reputation"].map(rep_map).fillna(1).astype(int)
 
    df["click_per_freq"]        = df["click_duration"] / (df["click_frequency"] + 1e-6)
    df["bot_proxy"]             = df["proxy_usage"]    * df["ip_rep_score"]
    df["bot_vpn"]               = df["VPN_usage"]      * df["ip_rep_score"]
    df["low_scroll_fast_click"] = ((df["scroll_depth"] < 20) & (df["click_duration"] < 0.5)).astype(int)
    df["high_freq_short_dur"]   = ((df["click_frequency"] > 8) & (df["click_duration"] < 0.5)).astype(int)
    df["mouse_per_keystroke"]   = df["mouse_movement"] / (df["keystrokes_detected"] + 1e-6)
    df["recency_x_freq"]        = df["click_frequency"] / (df["time_since_last_click"] + 1e-6)

    df['ip_click_count'] = df.groupby('ip_address')['timestamp'].transform('count')
    df['ip_duration_std'] = df.groupby('ip_address')['click_duration'].transform('std').fillna(0)
    df['ip_mouse_mean'] = df.groupby('ip_address')['mouse_movement'].transform('mean')

    from urllib.parse import urlparse
    def extract_domain(url: str) -> str:
        if pd.isna(url):
            return "unknown"
        try:
            if not str(url).startswith(('http://', 'https://')):
                url = 'http://' + str(url)
            netloc = urlparse(url).netloc
            if netloc.startswith('www.'):
                netloc = netloc[4:]
            return netloc.lower()
        except Exception:
            return "unknown"
    df['referrer_url'] = df['referrer_url'].apply(extract_domain)
    df['page_url'] = df['page_url'].apply(extract_domain)
 
    return df
 
train_df = engineer_features(train_df)
val_df   = engineer_features(val_df)
test_df  = engineer_features(test_df)
 
# ──────────────────────────────────────────────
# 3. FEATURE SETS
# ──────────────────────────────────────────────
TARGET = "is_fraudulent"
 
NUMERIC_FEATURES = [
    "click_duration", "scroll_depth", "mouse_movement", "keystrokes_detected",
    "click_frequency", "time_since_last_click",
    "VPN_usage", "proxy_usage",
    "hour", "day_of_week", "is_night", "is_weekend",
    "click_per_freq", "bot_proxy", "bot_vpn",
    "low_scroll_fast_click", "high_freq_short_dur",
    "mouse_per_keystroke", "recency_x_freq",
]
 
CATEGORICAL_FEATURES = [
    "device_type", 
    "browser", 
    "operating_system",
    "ad_position", 
    "referrer_url", 
    "page_url"
]
 
def split_xy(df):
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES], df[TARGET]
 
X_train, y_train = split_xy(train_df)
X_val,   y_val   = split_xy(val_df)
X_test,  y_test  = split_xy(test_df)
 
# ──────────────────────────────────────────────
# 4. PREPROCESSING
# ──────────────────────────────────────────────
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])
 
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("te", TargetEncoder(target_type="binary", smooth="auto")),
])
 
preprocessor = ColumnTransformer([
    ("num", numeric_transformer,     NUMERIC_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES),
])
 
# ──────────────────────────────────────────────
# 5. BUILD PIPELINE  (SMOTE → GBM)
#    SMOTE lives inside an imblearn Pipeline so it
#    only sees training folds, never val/test data.
# ──────────────────────────────────────────────
#  Imbalance ratio: ~3:1 legit:fraud → scale_pos_weight ≈ 3
n_legit = (y_train == 0).sum()
n_fraud = (y_train == 1).sum()
pos_weight = n_legit / n_fraud
print(f"\nClass ratio  legit:fraud = {pos_weight:.2f}:1")
 
model = ImbPipeline([
    ("prep",  preprocessor),
    ("smote", SMOTE(sampling_strategy=1.0, random_state=42)),   # partial oversample
    ("clf",   GradientBoostingClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=15,
        random_state=42,
    )),
])
 
model.fit(X_train, y_train)
 
# ──────────────────────────────────────────────
# 6. THRESHOLD TUNING ON VALIDATION SET
#    Find the threshold that maximises F1 on val,
#    then apply that same threshold to test.
# ──────────────────────────────────────────────
val_probs  = model.predict_proba(X_val)[:, 1]
 
precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)

# Calculate F1 for every candidate threshold
f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-9)
best_idx   = np.argmax(f1_scores)
best_thr   = thresholds[best_idx]
 
print(f"Best threshold (val F1 = {f1_scores[best_idx]:.4f})  →  {best_thr:.4f}\n")
 
def predict_at_threshold(probs, threshold):
    return (probs >= threshold).astype(int)
 
# ──────────────────────────────────────────────
# 7. EVALUATION HELPER
# ──────────────────────────────────────────────
def detailed_report(y_true, y_pred, title="Evaluation"):
    cm             = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
 
    precision   = precision_score(y_true, y_pred, zero_division=0)
    recall_tpr  = recall_score(y_true, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr         = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1          = f1_score(y_true, y_pred, zero_division=0)
 
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
 
    print("\n  Confusion Matrix")
    print("  ┌────────────────────────────────────────┐")
    print("  │                   Predicted             │")
    print("  │              Legit        Fraud         │")
    print(f"  │  Actual Legit  {tn:>8}     {fp:>8}     │")
    print(f"  │  Actual Fraud  {fn:>8}     {tp:>8}     │")
    print("  └────────────────────────────────────────┘")
 
    print("\n  Core Metrics")
    print(f"  {'Precision':<32} {precision:.4f}")
    print(f"  {'Recall / TPR (Sensitivity)':<32} {recall_tpr:.4f}")
    print(f"  {'Specificity (TNR)':<32} {specificity:.4f}")
    print(f"  {'False Positive Rate (FPR)':<32} {fpr:.4f}")
    print(f"  {'F1 Score':<32} {f1:.4f}")
 
    print("\n  Full Classification Report")
    print(classification_report(
        y_true, y_pred,
        target_names=["Legit (0)", "Fraud (1)"],
        zero_division=0,
    ))
 
# ──────────────────────────────────────────────
# 8. REPORTS
# ──────────────────────────────────────────────
# -- Validation (default 0.5 threshold) --
y_val_default = predict_at_threshold(val_probs, 0.50)
detailed_report(y_val, y_val_default, title="Validation Set  [threshold = 0.50]")
 
# -- Validation (tuned threshold) --
y_val_tuned = predict_at_threshold(val_probs, best_thr)
detailed_report(y_val, y_val_tuned, title=f"Validation Set  [threshold = {best_thr:.4f}  ← tuned]")
 
# -- Test (tuned threshold applied to unseen data) --
test_probs   = model.predict_proba(X_test)[:, 1]
y_test_tuned = predict_at_threshold(test_probs, best_thr)
detailed_report(y_test, y_test_tuned, title=f"Test Set  [threshold = {best_thr:.4f}  ← tuned, final]")
 
# ──────────────────────────────────────────────
# 9. FEATURE IMPORTANCES  (top 20)
# ──────────────────────────────────────────────
if CATEGORICAL_FEATURES:
    cat_names = list(model.named_steps["prep"]
           .named_transformers_["cat"]
           .named_steps["te"]
           .get_feature_names_out(CATEGORICAL_FEATURES))
else:
    cat_names = []

feature_names = NUMERIC_FEATURES + cat_names
 
importances = model.named_steps["clf"].feature_importances_
top_n = min(20, len(feature_names)) # Ensure we don't ask for 20 if we have fewer
idx   = np.argsort(importances)[::-1][:top_n]
 
print("=" * 60)
print("  Feature Importances  (Gini impurity decrease)")
print("=" * 60)
for rank, i in enumerate(idx, 1):
    bar = "█" * int(importances[i] * 400)
    print(f"  {rank:>2}. {feature_names[i]:<38}  {importances[i]:.4f}  {bar}")
print()