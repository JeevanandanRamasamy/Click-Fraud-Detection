import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Ignore benign plotting warnings
warnings.filterwarnings('ignore')

# ─── 1. CONFIGURATION ─────────────────────────────────────────────────────────
DATA_PATH = 'click_fraud_dataset.csv'
OUTPUT_DIR = 'eda_plots'
TARGET = 'is_fraudulent'

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

# ─── 2. LOAD & PREPARE DATA ───────────────────────────────────────────────────
print(f"Loading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)

# Parse timestamp if it exists to extract EDA-friendly features
if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek

# Drop IDs to avoid plotting garbage
drop_cols = ['click_id', 'user_id']
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# Separate feature types
numeric_cols = df.select_dtypes(include=['number']).columns.drop(TARGET).tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

print(f"Dataset shape: {df.shape}")
print(f"Numeric features: {len(numeric_cols)}")
print(f"Categorical features: {len(categorical_cols)}")

# ─── 3. TARGET DISTRIBUTION ───────────────────────────────────────────────────
def plot_target_distribution():
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x=TARGET, palette=['#2ecc71', '#e74c3c'])
    plt.title('Target Class Distribution (Imbalance Check)')
    
    # Add percentage labels
    total = len(df)
    for p in ax.patches:
        percentage = f'{100 * p.get_height() / total:.1f}%'
        x = p.get_x() + p.get_width() / 2 - 0.05
        y = p.get_height() + (total * 0.01)
        ax.annotate(percentage, (x, y), ha='center')
        
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/00_target_distribution.png")
    plt.close()

# ─── 4. NUMERIC FEATURES (DISTRIBUTIONS & SEPARATION) ─────────────────────────
def plot_numeric_features():
    print("Generating numeric boxplots and KDEs...")
    for col in numeric_cols:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Boxplot to see median shifts and outliers
        sns.boxplot(data=df, x=TARGET, y=col, ax=axes[0], palette=['#2ecc71', '#e74c3c'])
        axes[0].set_title(f'{col}: Boxplot by Class')
        
        # Plot 2: KDE Plot to see overlapping distributions
        sns.kdeplot(data=df, x=col, hue=TARGET, fill=True, ax=axes[1], common_norm=False, palette=['#2ecc71', '#e74c3c'])
        axes[1].set_title(f'{col}: Density by Class')
        
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/num_{col}.png")
        plt.close()

# ─── 5. CATEGORICAL FEATURES (PROPORTIONS) ────────────────────────────────────
def plot_categorical_features():
    print("Generating categorical bar charts...")
    for col in categorical_cols:
        unique_vals = df[col].nunique()
        
        # Handle high cardinality safely
        if unique_vals > 20:
            print(f"  Skipping standard plot for {col} (High Cardinality: {unique_vals} unique values). Plotting Top 15 instead.")
            top_cats = df[col].value_counts().nlargest(15).index
            plot_df = df[df[col].isin(top_cats)]
            title_suffix = "(Top 15 Only)"
        else:
            plot_df = df
            title_suffix = ""

        plt.figure(figsize=(10, 6))
        
        # Calculate fraud rate per category
        fraud_rates = plot_df.groupby(col)[TARGET].mean().sort_values(ascending=False).reset_index()
        
        sns.barplot(data=fraud_rates, x=TARGET, y=col, palette="Reds_r")
        plt.title(f'Fraud Rate by {col} {title_suffix}')
        plt.xlabel('Fraud Rate (%)')
        plt.ylabel(col)
        
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/cat_{col}.png")
        plt.close()

# ─── 6. CORRELATION HEATMAP ───────────────────────────────────────────────────
def plot_correlation_matrix():
    print("Generating correlation heatmap...")
    plt.figure(figsize=(12, 10))
    
    # Calculate correlations (only on numeric cols + target)
    corr_cols = numeric_cols + [TARGET]
    corr = df[corr_cols].corr()
    
    # Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # Draw the heatmap
    sns.heatmap(corr, mask=mask, cmap='coolwarm', vmax=1, vmin=-1, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .5}, annot=False)
    
    plt.title('Numeric Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/99_correlation_matrix.png")
    plt.close()

# ─── EXECUTE ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    plot_target_distribution()
    plot_numeric_features()
    plot_categorical_features()
    plot_correlation_matrix()
    print(f"EDA complete! All plots have been saved to the '{OUTPUT_DIR}/' directory.")