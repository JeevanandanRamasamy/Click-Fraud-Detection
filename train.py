import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train_split.csv')
val_df = pd.read_csv('val_split.csv')

target = 'is_fraudulent'

def preprocess(df):
    df = df.copy()
    # Parse timestamp and extract features
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['day_of_month'] = df['timestamp'].dt.day
    df['month'] = df['timestamp'].dt.month
    return df

train_df = preprocess(train_df)
val_df = preprocess(val_df)

# Define feature columns
categorical_cols = ['device_type', 'browser', 'operating_system', 'device_ip_reputation']
numeric_cols = ['click_duration', 'scroll_depth', 'mouse_movement', 'keystrokes_detected',
                'hour', 'day_of_week', 'day_of_month', 'month']

X_train = train_df[categorical_cols + numeric_cols]
y_train = train_df[target]
X_val = val_df[categorical_cols + numeric_cols]
y_val = val_df[target]

# Preprocessor
preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
    ('num', 'passthrough', numeric_cols)
])

# Compute class weight ratio
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos if pos > 0 else 1.0

print(f"Class distribution - Negative: {neg}, Positive: {pos}, scale_pos_weight: {scale_pos_weight:.2f}")

# Build pipeline with LightGBM
model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', model)
])

pipeline.fit(X_train, y_train)

# Get predicted probabilities
y_prob = pipeline.predict_proba(X_val)[:, 1]

# Find best threshold for F1
best_f1 = 0
best_threshold = 0.5
for threshold in np.arange(0.1, 0.9, 0.01):
    y_pred = (y_prob >= threshold).astype(int)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print(f"Best threshold: {best_threshold:.2f}")
print(f"Validation F1 Score: {best_f1:.4f}")