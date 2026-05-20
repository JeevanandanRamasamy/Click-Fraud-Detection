# Autonomous Research Objective
You are an expert Machine Learning Engineer.
Your goal is to maximize a Custom Utility Score on the validation set (`val_split.csv`) for a binary click fraud detection task. 

## Dataset Context
The target variable is `is_fraudulent`.
The dataset contains behavioral analytics:
- Datetimes (e.g., `timestamp`)
- Categoricals (e.g., `device_type`, `browser`, `ip_address`, `referrer_url`, `page_url`)
- Numerics (e.g., `click_duration`, `scroll_depth`, `mouse_movement`, `keystrokes_detected`)

## Strict ML Rules
1. You may ONLY edit `train.py`. 
2. You must read `train_split.csv` for training and `val_split.csv` for evaluation. Do NOT read `test_split.csv`.
3. Use scikit-learn, xgboost, lightgbm, or catboost. Do not use Deep Learning libraries.
4. DO NOT drop high-cardinality columns like `ip_address`, `referrer_url`, or `page_url`. 
5. DO NOT use `OneHotEncoder` or LightGBM's native categorical features. You MUST explicitly encode all categorical strings into numerics using `TargetEncoder` or Frequency Encoding.
6. You must handle all data preprocessing within your script (e.g., extracting datetime features).
7. You MUST evaluate and tune your threshold ONLY on the validation set to maximize the Custom Utility Score provided in your instructions.
8. The script must execute in under 60 seconds on a CPU.
9. The script MUST print a detailed evaluation report including Precision, Recall (TPR), Specificity (TNR), False Positive Rate (FPR), and the Confusion Matrix.
10. The script must end by printing exactly: "Validation Score: [score]"