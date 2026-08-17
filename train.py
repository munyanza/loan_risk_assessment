#!/usr/bin/env python3
"""
LOAN DEFAULT PREDICTION - COMPLETE TRAINING PIPELINE
=====================================================
This script trains a Random Forest model to predict loan defaults.
It includes:
- Data loading and cleaning
- Exploratory Data Analysis with visualizations
- Feature engineering
- Model training with hyperparameter tuning
- Model evaluation with multiple metrics
- Feature importance analysis
- Model saving
- Comprehensive logging
- Visualizations saved to /visuals folder
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, 
    confusion_matrix, 
    classification_report,
    roc_auc_score,
    roc_curve
)
from sklearn.impute import SimpleImputer
import joblib
import logging
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================
# SETUP: Create directories and logging
# ============================================

# Create necessary directories
directories = ['logs', 'models', 'visuals', 'predictions']
for dir_name in directories:
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
        print(f"✅ Created directory: {dir_name}")

# Setup logging
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"logs/training_{timestamp}.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("=" * 80)
logger.info("🏦 LOAN DEFAULT PREDICTION - TRAINING PIPELINE")
logger.info("=" * 80)
logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"Log file: {log_filename}")

# ============================================
# 1. DATA LOADING
# ============================================

logger.info("\n" + "=" * 60)
logger.info("📂 STEP 1: LOADING DATA")
logger.info("=" * 60)

try:
    df = pd.read_csv('data/loan_data.csv')
    logger.info(f"✅ Loaded {len(df):,} rows and {len(df.columns)} columns")
    logger.info(f"   Columns: {df.columns.tolist()}")
except FileNotFoundError:
    logger.error("❌ File 'data/loan_data.csv' not found!")
    logger.error("   Please place your CSV file in the 'data/' folder")
    exit(1)

# Display basic info
logger.info("\n📊 Data Overview:")
logger.info(f"   Shape: {df.shape}")
logger.info(f"   Memory usage: {df.memory_usage().sum() / 1024**2:.2f} MB")

# ============================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================

logger.info("\n" + "=" * 60)
logger.info("📊 STEP 2: EXPLORATORY DATA ANALYSIS")
logger.info("=" * 60)

# Basic statistics
logger.info("\n📈 Descriptive Statistics:")
logger.info("\n" + df.describe().to_string())

# Check for missing values
logger.info("\n🔍 Missing Values:")
missing = df.isnull().sum()
if missing.sum() > 0:
    logger.warning(f"   Found missing values:\n{missing[missing > 0]}")
    # Impute missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    imputer = SimpleImputer(strategy='median')
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    logger.info("   ✅ Missing values imputed with median")
else:
    logger.info("   ✅ No missing values found")

# ============================================
# 3. VISUALIZATIONS
# ============================================

logger.info("\n" + "=" * 60)
logger.info("📊 STEP 3: GENERATING VISUALIZATIONS")
logger.info("=" * 60)

# Set style for better looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 3.1 Target Distribution
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#2ecc71', '#e74c3c']
df['loan_status'].value_counts().plot(
    kind='bar', 
    ax=ax,
    color=colors,
    edgecolor='black'
)
ax.set_title('Loan Default Distribution', fontsize=16, fontweight='bold')
ax.set_xlabel('Loan Status (0 = No Default, 1 = Default)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_xticklabels(['No Default', 'Default'], rotation=0)

# Add percentage labels
total = len(df)
for i, v in enumerate(df['loan_status'].value_counts().values):
    percentage = v / total * 100
    ax.text(i, v + 100, f'{v:,}\n({percentage:.1f}%)', 
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('visuals/target_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/target_distribution.png")

# 3.2 Age Distribution
fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(df['person_age'], bins=30, color='#3498db', edgecolor='black', alpha=0.7)
ax.axvline(df['person_age'].mean(), color='red', linestyle='--', 
           label=f"Mean: {df['person_age'].mean():.1f}")
ax.axvline(df['person_age'].median(), color='green', linestyle='--', 
           label=f"Median: {df['person_age'].median():.1f}")
ax.set_title('Age Distribution of Borrowers', fontsize=16, fontweight='bold')
ax.set_xlabel('Age', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig('visuals/age_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/age_distribution.png")

# 3.3 Income vs Default
fig, ax = plt.subplots(figsize=(12, 6))
default_income = df[df['loan_status'] == 1]['person_income']
no_default_income = df[df['loan_status'] == 0]['person_income']

ax.hist([no_default_income, default_income], bins=50, alpha=0.6, 
        label=['No Default', 'Default'], color=['#2ecc71', '#e74c3c'], edgecolor='black')
ax.set_xlabel('Income', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Income Distribution by Loan Status', fontsize=16, fontweight='bold')
ax.legend()
ax.set_xlim(0, 500000)  # Limit to remove extreme outliers
plt.tight_layout()
plt.savefig('visuals/income_vs_default.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/income_vs_default.png")

# 3.4 Credit Score Distribution
fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(df['credit_score'], bins=30, color='#9b59b6', edgecolor='black', alpha=0.7)
ax.axvline(df['credit_score'].mean(), color='red', linestyle='--', 
           label=f"Mean: {df['credit_score'].mean():.1f}")
ax.set_title('Credit Score Distribution', fontsize=16, fontweight='bold')
ax.set_xlabel('Credit Score', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig('visuals/credit_score_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/credit_score_distribution.png")

# 3.5 Loan Amount Distribution
fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(df['loan_amnt'], bins=30, color='#e67e22', edgecolor='black', alpha=0.7)
ax.axvline(df['loan_amnt'].mean(), color='red', linestyle='--', 
           label=f"Mean: ${df['loan_amnt'].mean():,.0f}")
ax.set_title('Loan Amount Distribution', fontsize=16, fontweight='bold')
ax.set_xlabel('Loan Amount ($)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig('visuals/loan_amount_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/loan_amount_distribution.png")

# 3.6 Education vs Default Rate
fig, ax = plt.subplots(figsize=(12, 6))
education_default = df.groupby('person_education')['loan_status'].mean().sort_values()
education_default.plot(kind='bar', ax=ax, color='#1abc9c', edgecolor='black')
ax.set_title('Default Rate by Education Level', fontsize=16, fontweight='bold')
ax.set_xlabel('Education Level', fontsize=12)
ax.set_ylabel('Default Rate', fontsize=12)
ax.set_ylim(0, max(education_default) * 1.2)
for i, v in enumerate(education_default.values):
    ax.text(i, v + 0.005, f'{v:.2%}', ha='center', va='bottom', fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('visuals/education_vs_default.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/education_vs_default.png")

# 3.7 Home Ownership vs Default
fig, ax = plt.subplots(figsize=(10, 6))
home_default = df.groupby('person_home_ownership')['loan_status'].mean().sort_values()
home_default.plot(kind='bar', ax=ax, color='#e74c3c', edgecolor='black')
ax.set_title('Default Rate by Home Ownership', fontsize=16, fontweight='bold')
ax.set_xlabel('Home Ownership Type', fontsize=12)
ax.set_ylabel('Default Rate', fontsize=12)
for i, v in enumerate(home_default.values):
    ax.text(i, v + 0.005, f'{v:.2%}', ha='center', va='bottom', fontweight='bold')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('visuals/home_ownership_vs_default.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/home_ownership_vs_default.png")

# 3.8 Correlation Matrix
fig, ax = plt.subplots(figsize=(14, 10))
numeric_df = df.select_dtypes(include=[np.number])
correlation = numeric_df.corr()
mask = np.triu(np.ones_like(correlation, dtype=bool))
sns.heatmap(correlation, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title('Correlation Matrix of Numeric Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('visuals/correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/correlation_matrix.png")

logger.info(f"\n📊 Generated {8} visualization files in 'visuals/' folder")

# ============================================
# 4. FEATURE ENGINEERING
# ============================================

logger.info("\n" + "=" * 60)
logger.info("🔧 STEP 4: FEATURE ENGINEERING")
logger.info("=" * 60)

# Create new features
df['debt_to_income'] = df['loan_amnt'] / df['person_income']
df['age_experience_ratio'] = df['person_age'] / (df['person_emp_exp'] + 1)
df['loan_per_year'] = df['loan_amnt'] / (df['cb_person_cred_hist_length'] + 1)
df['high_credit_score'] = (df['credit_score'] > 700).astype(int)
df['high_interest'] = (df['loan_int_rate'] > 15).astype(int)

logger.info("✅ Created new features:")
logger.info(f"   - debt_to_income: Loan amount / Income")
logger.info(f"   - age_experience_ratio: Age / (Experience + 1)")
logger.info(f"   - loan_per_year: Loan amount / Credit history length")
logger.info(f"   - high_credit_score: Credit score > 700 (binary)")
logger.info(f"   - high_interest: Interest rate > 15% (binary)")

# ============================================
# 5. DATA PREPROCESSING
# ============================================

logger.info("\n" + "=" * 60)
logger.info("🔄 STEP 5: DATA PREPROCESSING")
logger.info("=" * 60)

# Separate features and target
X = df.drop('loan_status', axis=1)
y = df['loan_status']

logger.info(f"✅ Features shape: {X.shape}")
logger.info(f"✅ Target shape: {y.shape}")

# Identify column types
text_columns = X.select_dtypes(include=['object']).columns.tolist()
numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()

logger.info(f"\n📋 Column Types:")
logger.info(f"   Text columns ({len(text_columns)}): {text_columns}")
logger.info(f"   Numeric columns ({len(numeric_columns)}): {numeric_columns}")

# One-hot encode text columns
X_encoded = pd.get_dummies(X, columns=text_columns, drop_first=True)
logger.info(f"\n✅ After encoding: {len(X_encoded.columns)} features")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

logger.info(f"\n📊 Data Split:")
logger.info(f"   Training: {len(X_train):,} rows ({len(X_train)/len(X)*100:.1f}%)")
logger.info(f"   Testing: {len(X_test):,} rows ({len(X_test)/len(X)*100:.1f}%)")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logger.info("✅ Features scaled successfully")

# ============================================
# 6. MODEL TRAINING
# ============================================

logger.info("\n" + "=" * 60)
logger.info("🧠 STEP 6: MODEL TRAINING")
logger.info("=" * 60)

# Base model
base_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'  # Handle imbalanced data
)
base_model.fit(X_train_scaled, y_train)

# Evaluate base model
y_pred_base = base_model.predict(X_test_scaled)
accuracy_base = accuracy_score(y_test, y_pred_base)
logger.info(f"\n📊 Base Model Performance:")
logger.info(f"   Accuracy: {accuracy_base:.4f} ({accuracy_base:.2%})")

# Hyperparameter Tuning with GridSearch
logger.info("\n🔍 Performing Hyperparameter Tuning...")

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),
    param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=0
)

grid_search.fit(X_train_scaled, y_train)

logger.info(f"\n✅ Best Parameters:")
for param, value in grid_search.best_params_.items():
    logger.info(f"   {param}: {value}")

logger.info(f"   Best CV Score: {grid_search.best_score_:.4f}")

# Train best model
best_model = grid_search.best_estimator_
best_model.fit(X_train_scaled, y_train)

# Evaluate best model
y_pred_best = best_model.predict(X_test_scaled)
accuracy_best = accuracy_score(y_test, y_pred_best)
y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_proba)

logger.info(f"\n📊 Best Model Performance:")
logger.info(f"   Accuracy: {accuracy_best:.4f} ({accuracy_best:.2%})")
logger.info(f"   ROC-AUC: {roc_auc:.4f}")
logger.info(f"   Improvement: {((accuracy_best - accuracy_base) / accuracy_base * 100):.2f}%")

# Cross-validation
cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5)
logger.info(f"\n📊 Cross-Validation (5-fold):")
logger.info(f"   Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
logger.info(f"   Scores: {cv_scores}")

# ============================================
# 7. MODEL EVALUATION
# ============================================

logger.info("\n" + "=" * 60)
logger.info("📊 STEP 7: DETAILED EVALUATION")
logger.info("=" * 60)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
logger.info("\n📊 Confusion Matrix:")
logger.info(f"   ┌─────────────┬──────────────┐")
logger.info(f"   │             │  Predicted   │")
logger.info(f"   ├─────────────┼──────────────┤")
logger.info(f"   │ Actual 0    │  {cm[0][0]:>6} (TN)  │")
logger.info(f"   │ Actual 1    │  {cm[1][0]:>6} (FN)  │")
logger.info(f"   ├─────────────┼──────────────┤")
logger.info(f"   │ Actual 0    │  {cm[0][1]:>6} (FP)  │")
logger.info(f"   │ Actual 1    │  {cm[1][1]:>6} (TP)  │")
logger.info(f"   └─────────────┴──────────────┘")

# Classification Report
logger.info("\n📊 Classification Report:")
logger.info("   " + "-" * 60)
logger.info(f"   {'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
logger.info("   " + "-" * 60)
report = classification_report(y_test, y_pred_best, target_names=['No Default', 'Default'], output_dict=True)
for class_name in ['No Default', 'Default']:
    logger.info(f"   {class_name:<15} {report[class_name]['precision']:.4f}     {report[class_name]['recall']:.4f}     {report[class_name]['f1-score']:.4f}     {report[class_name]['support']:>6}")
logger.info("   " + "-" * 60)

# ============================================
# 8. FEATURE IMPORTANCE
# ============================================

logger.info("\n" + "=" * 60)
logger.info("⭐ STEP 8: FEATURE IMPORTANCE ANALYSIS")
logger.info("=" * 60)

feature_importance = best_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

logger.info("\n📊 Top 10 Most Important Features:")
logger.info("   " + "-" * 70)
logger.info(f"   {'Rank':<6} {'Feature':<40} {'Importance':<12} {'Cumulative':<12}")
logger.info("   " + "-" * 70)
cumulative = 0
for i, row in feature_importance_df.head(10).iterrows():
    rank = list(feature_importance_df.head(10).index).index(i) + 1
    cumulative += row['Importance']
    logger.info(f"   #{rank:<5} {row['Feature']:<40} {row['Importance']:.4f}     {cumulative:.4f}")

# Save feature importance visualization
fig, ax = plt.subplots(figsize=(12, 8))
top_features = feature_importance_df.head(15)
plt.barh(top_features['Feature'], top_features['Importance'], color='#3498db')
ax.set_xlabel('Importance', fontsize=12)
ax.set_title('Top 15 Most Important Features', fontsize=16, fontweight='bold')
ax.invert_yaxis()  # Highest importance at top
plt.tight_layout()
plt.savefig('visuals/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("\n✅ Saved: visuals/feature_importance.png")

# ============================================
# 9. CONFUSION MATRIX VISUALIZATION
# ============================================

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Default', 'Default'],
            yticklabels=['No Default', 'Default'],
            ax=ax)
ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
plt.tight_layout()
plt.savefig('visuals/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/confusion_matrix.png")

# ============================================
# 10. ROC CURVE
# ============================================

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, label=f'Random Forest (AUC = {roc_auc:.3f})', color='#2ecc71', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.500)')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve', fontsize=16, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('visuals/roc_curve.png', dpi=300, bbox_inches='tight')
plt.close()
logger.info("✅ Saved: visuals/roc_curve.png")

# ============================================
# 11. SAVE MODEL AND ARTIFACTS
# ============================================

logger.info("\n" + "=" * 60)
logger.info("💾 STEP 9: SAVING MODEL AND ARTIFACTS")
logger.info("=" * 60)

# Save model
joblib.dump(best_model, 'models/loan_model.pkl')
logger.info("✅ Model saved: models/loan_model.pkl")

# Save scaler
joblib.dump(scaler, 'models/scaler.pkl')
logger.info("✅ Scaler saved: models/scaler.pkl")

# Save feature names
joblib.dump(X_encoded.columns.tolist(), 'models/feature_names.pkl')
logger.info("✅ Feature names saved: models/feature_names.pkl")

# Save feature importance
feature_importance_df.to_csv('models/feature_importance.csv', index=False)
logger.info("✅ Feature importance saved: models/feature_importance.csv")

# Save model metadata
metadata = {
    'model_type': 'RandomForestClassifier',
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'n_features': X_encoded.shape[1],
    'n_training_samples': len(X_train),
    'n_test_samples': len(X_test),
    'accuracy': accuracy_best,
    'roc_auc': roc_auc,
    'best_params': grid_search.best_params_,
    'cv_mean_score': cv_scores.mean(),
    'cv_std_score': cv_scores.std(),
    'feature_importance': feature_importance_df.head(10).to_dict()
}

import json
with open('models/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2, default=str)
logger.info("✅ Metadata saved: models/metadata.json")

# ============================================
# 12. TRAINING SUMMARY
# ============================================

logger.info("\n" + "=" * 80)
logger.info("📈 TRAINING SUMMARY")
logger.info("=" * 80)
logger.info(f"\n📊 Dataset Statistics:")
logger.info(f"   Total Samples: {len(df):,}")
logger.info(f"   Features: {X_encoded.shape[1]}")
logger.info(f"   Default Rate: {sum(y)/len(y)*100:.2f}%")

logger.info(f"\n📊 Model Performance:")
logger.info(f"   Accuracy: {accuracy_best:.4f} ({accuracy_best:.2%})")
logger.info(f"   ROC-AUC: {roc_auc:.4f}")
logger.info(f"   CV Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

logger.info(f"\n🔧 Best Parameters:")
for param, value in grid_search.best_params_.items():
    logger.info(f"   {param}: {value}")

logger.info(f"\n⭐ Top 5 Features:")
for i, row in feature_importance_df.head(5).iterrows():
    rank = list(feature_importance_df.head(5).index).index(i) + 1
    logger.info(f"   #{rank}: {row['Feature']} ({row['Importance']:.4f})")

logger.info(f"\n📁 Saved Files:")
logger.info(f"   Models: models/ (4 files)")
logger.info(f"   Visualizations: visuals/ (8 files)")
logger.info(f"   Logs: {log_filename}")

logger.info("\n" + "=" * 80)
logger.info("✅ TRAINING COMPLETED SUCCESSFULLY!")
logger.info("=" * 80)
logger.info(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"Total time: {datetime.now().strftime('%H:%M:%S')}")