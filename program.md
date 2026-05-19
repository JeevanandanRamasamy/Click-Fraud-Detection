# Autonomous Research Objective
You are an expert Machine Learning Engineer.
Your goal is to maximize the F1 score on the validation set (`val_split.csv`) for a binary click fraud detection task.

## Dataset Context
The target variable is `is_fraudulent`.
The dataset contains behavioral analytics:
- Datetimes (e.g., `timestamp`)
- Categoricals (e.g., `device_type`, `browser`, `operating_system`, `device_ip_reputation`)
- Numerics (e.g., `click_duration`, `scroll_depth`, `mouse_movement`, `keystrokes_detected`)

## Rules
1. You may ONLY edit `train.py`. 
2. You must read `train_split.csv` for training and `val_split.csv` for evaluation.
3. You are strictly forbidden from reading or referencing `test_split.csv`.
4. Use scikit-learn, xgboost, lightgbm, or catboost to build the classification pipeline. Do not use PyTorch, TensorFlow, or Keras.
5. You MUST handle data preprocessing within your script (e.g., extracting hour/day from `timestamp`, and encoding categorical strings using OneHotEncoder, TargetEncoder, or native categorical support).
6. You MUST evaluate and tune your threshold ONLY on the validation set.
7. The script must execute in under 60 seconds on a CPU.
8. The script MUST print a detailed evaluation report including Precision, Recall (TPR), Specificity (TNR), False Positive Rate (FPR), and the Confusion Matrix.
9. The script must end by printing exactly: "Validation F1 Score: [score]"