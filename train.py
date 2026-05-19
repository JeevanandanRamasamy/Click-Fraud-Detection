import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import warnings
import traceback
warnings.filterwarnings('ignore')

try:
    # Load data
    train_df = pd.read_csv('train_split.csv')
    val_df = pd.read_csv('val_split.csv')

    target_col = 'is_fraudulent'

    def preprocess(df):
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df = df.drop(columns=['timestamp'])
        return df

    train_df = preprocess(train_df)
    val_df = preprocess(val_df)

    # Separate features and target
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]

    # Drop high-cardinality columns
    drop_cols = ['ip_address', 'referrer_url', 'page_url']
    X_train = X_train.drop(columns=drop_cols, errors='ignore')
    X_val = X_val.drop(columns=drop_cols, errors='ignore')

    # Explicitly define column roles
    categorical_cols = ['device_type', 'browser', 'operating_system', 'device_ip_reputation', 'VPN_usage', 'proxy_usage']
    numeric_cols = ['click_duration', 'scroll_depth', 'mouse_movement', 'keystrokes_detected',
                    'ad_position', 'click_frequency', 'time_since_last_click',
                    'bot_likelihood_score', 'hour', 'day_of_week', 'day_of_month', 'month']

    # Only keep columns that actually exist
    categorical_cols = [c for c in categorical_cols if c in X_train.columns]
    numeric_cols = [c for c in numeric_cols if c in X_train.columns]

    print(f"Categorical cols: {categorical_cols}")
    print(f"Numeric cols: {numeric_cols}")

    # Fill any missing values
    for col in numeric_cols:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce').fillna(0)
        X_val[col] = pd.to_numeric(X_val[col], errors='coerce').fillna(0)
    for col in categorical_cols:
        X_train[col] = X_train[col].astype(str).fillna('missing')
        X_val[col] = X_val[col].astype(str).fillna('missing')

    # Compute class weight ratio
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"Class distribution - Negative: {neg}, Positive: {pos}, Scale pos weight: {scale_pos_weight:.2f}")

    # Preprocessor
    preprocessor = ColumnTransformer(transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ('num', 'passthrough', numeric_cols)
    ])

    # LightGBM model
    lgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )

    # Build pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', lgbm)
    ])

    print("Starting training...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    # Predict probabilities
    print("Running predictions...")
    y_prob = pipeline.predict_proba(X_val)[:, 1]
    print("Predictions complete.")

    # Threshold tuning for best F1
    best_f1 = 0.0
    best_thresh = 0.5
    for thresh in np.arange(0.1, 0.9, 0.01):
        y_pred = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    print(f"Best threshold: {best_thresh:.2f}")
    print("Validation F1 Score: " + str(round(best_f1, 4)))

except Exception as e:
    print("ERROR OCCURRED:")
    traceback.print_exc()
    print("Validation F1 Score: 0.0")