#!/usr/bin/env python3
"""
LOAN DEFAULT PREDICTION - PREDICTION SCRIPT
============================================
This script loads the trained model and makes predictions on new data.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime
import os
import json

# Setup directories
os.makedirs('logs', exist_ok=True)
os.makedirs('predictions', exist_ok=True)

# Setup logging
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"logs/prediction_{timestamp}.log"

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
logger.info("🔮 LOAN DEFAULT PREDICTION - PREDICTION ENGINE")
logger.info("=" * 80)
logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"Log file: {log_filename}")

# ============================================
# LOAD MODEL
# ============================================

logger.info("\n" + "=" * 60)
logger.info("📂 LOADING SAVED MODEL")
logger.info("=" * 60)

try:
    model = joblib.load('models/loan_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    
    # Load metadata
    with open('models/metadata.json', 'r') as f:
        metadata = json.load(f)
    
    logger.info("✅ Model loaded successfully!")
    logger.info(f"   Model Type: {metadata['model_type']}")
    logger.info(f"   Training Date: {metadata['training_date']}")
    logger.info(f"   Accuracy: {metadata['accuracy']:.4f}")
    logger.info(f"   Features: {len(feature_names)}")
except Exception as e:
    logger.error(f"❌ Error loading model: {e}")
    logger.error("   Please run train.py first to train the model.")
    exit(1)

# ============================================
# PREDICTION FUNCTIONS
# ============================================

def predict_single(customer_data):
    """
    Predict a single customer
    
    Args:
        customer_data: dict with all required features
    
    Returns:
        dict: prediction results
    """
    # Convert to DataFrame
    df_customer = pd.DataFrame([customer_data])
    
    # Define text columns (must match training)
    text_columns = ['person_gender', 'person_education', 'person_home_ownership', 
                    'loan_intent', 'previous_loan_defaults_on_file']
    
    # Encode text columns
    encoded = pd.get_dummies(df_customer, columns=text_columns, drop_first=True)
    
    # Reindex to match training features
    encoded = encoded.reindex(columns=feature_names, fill_value=0)
    
    # Scale
    scaled = scaler.transform(encoded)
    
    # Predict
    prediction = model.predict(scaled)[0]
    probabilities = model.predict_proba(scaled)[0]
    
    return {
        'prediction': int(prediction),
        'prob_no_default': probabilities[0],
        'prob_default': probabilities[1],
        'risk_level': 'High' if probabilities[1] > 0.5 else ('Medium' if probabilities[1] > 0.3 else 'Low')
    }

def predict_batch(customers, save_results=True):
    """
    Predict multiple customers
    
    Args:
        customers: list of dicts with customer data
        save_results: bool, save to CSV
    
    Returns:
        DataFrame with predictions
    """
    results = []
    for customer in customers:
        result = predict_single(customer)
        results.append({**customer, **result})
    
    df_results = pd.DataFrame(results)
    
    if save_results:
        output_file = f"predictions/prediction_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df_results.to_csv(output_file, index=False)
        logger.info(f"✅ Results saved to: {output_file}")
    
    return df_results

def predict_from_csv(csv_file):
    """
    Predict from a CSV file
    
    Args:
        csv_file: path to CSV file
    
    Returns:
        DataFrame with predictions
    """
    logger.info(f"\n📂 Loading CSV: {csv_file}")
    df = pd.read_csv(csv_file)
    logger.info(f"✅ Loaded {len(df)} customers")
    
    # Convert to list of dicts
    customers = df.to_dict('records')
    
    # Predict
    results = predict_batch(customers, save_results=True)
    
    return results

# ============================================
# EXAMPLE PREDICTIONS
# ============================================

logger.info("\n" + "=" * 60)
logger.info("🔍 EXAMPLE PREDICTIONS")
logger.info("=" * 60)

# Example customers
sample_customers = [
    {
        'person_age': 30,
        'person_gender': 'male',
        'person_education': 'Bachelor',
        'person_income': 75000,
        'person_emp_exp': 5,
        'person_home_ownership': 'RENT',
        'loan_amnt': 20000,
        'loan_intent': 'EDUCATION',
        'loan_int_rate': 11.5,
        'loan_percent_income': 0.27,
        'cb_person_cred_hist_length': 4,
        'credit_score': 650,
        'previous_loan_defaults_on_file': 'No'
    },
    {
        'person_age': 45,
        'person_gender': 'female',
        'person_education': 'Master',
        'person_income': 120000,
        'person_emp_exp': 15,
        'person_home_ownership': 'MORTGAGE',
        'loan_amnt': 15000,
        'loan_intent': 'HOMEIMPROVEMENT',
        'loan_int_rate': 7.5,
        'loan_percent_income': 0.12,
        'cb_person_cred_hist_length': 10,
        'credit_score': 780,
        'previous_loan_defaults_on_file': 'No'
    },
    {
        'person_age': 25,
        'person_gender': 'male',
        'person_education': 'High School',
        'person_income': 35000,
        'person_emp_exp': 2,
        'person_home_ownership': 'RENT',
        'loan_amnt': 25000,
        'loan_intent': 'MEDICAL',
        'loan_int_rate': 16.5,
        'loan_percent_income': 0.71,
        'cb_person_cred_hist_length': 2,
        'credit_score': 520,
        'previous_loan_defaults_on_file': 'Yes'
    },
    {
        'person_age': 35,
        'person_gender': 'female',
        'person_education': 'Associate',
        'person_income': 65000,
        'person_emp_exp': 8,
        'person_home_ownership': 'OWN',
        'loan_amnt': 18000,
        'loan_intent': 'DEBTCONSOLIDATION',
        'loan_int_rate': 10.0,
        'loan_percent_income': 0.28,
        'cb_person_cred_hist_length': 5,
        'credit_score': 680,
        'previous_loan_defaults_on_file': 'No'
    },
    {
        'person_age': 55,
        'person_gender': 'male',
        'person_education': 'Doctorate',
        'person_income': 200000,
        'person_emp_exp': 25,
        'person_home_ownership': 'OWN',
        'loan_amnt': 10000,
        'loan_intent': 'VENTURE',
        'loan_int_rate': 5.5,
        'loan_percent_income': 0.05,
        'cb_person_cred_hist_length': 20,
        'credit_score': 810,
        'previous_loan_defaults_on_file': 'No'
    }
]

# Predict and display results
results = predict_batch(sample_customers, save_results=True)

logger.info("\n📊 Prediction Results:")
logger.info("   " + "-" * 80)
logger.info(f"   {'#':<3} {'Age':<5} {'Income':<12} {'Score':<8} {'Loan':<10} {'Result':<12} {'Risk':<8}")
logger.info("   " + "-" * 80)

for i, row in results.iterrows():
    result_text = '⚠️ DEFAULT' if row['prediction'] == 1 else '✅ NO DEFAULT'
    logger.info(f"   {i+1:<3} {row['person_age']:<5} ${row['person_income']:<11,} {row['credit_score']:<8} ${row['loan_amnt']:<9,} {result_text:<12} {row['risk_level']:<8}")

logger.info("   " + "-" * 80)

# Summary
default_count = sum(results['prediction'] == 1)
logger.info(f"\n📊 Summary:")
logger.info(f"   Total Customers: {len(results)}")
logger.info(f"   Predicted Defaults: {default_count} ({default_count/len(results)*100:.1f}%)")
logger.info(f"   Predicted No Defaults: {len(results) - default_count} ({(len(results)-default_count)/len(results)*100:.1f}%)")

# ============================================
# CSV PREDICTION (Optional)
# ============================================

logger.info("\n" + "=" * 60)
logger.info("📂 CSV PREDICTION (Optional)")
logger.info("=" * 60)

# Uncomment if you have a CSV file to predict
# csv_file = 'data/new_customers.csv'
# if os.path.exists(csv_file):
#     csv_results = predict_from_csv(csv_file)
# else:
#     logger.info("ℹ️  No CSV file found. Skipping CSV prediction.")
#     logger.info("   To predict from CSV, place your file at: data/new_customers.csv")

# ============================================
# INTERACTIVE PREDICTION
# ============================================

logger.info("\n" + "=" * 60)
logger.info("💡 INTERACTIVE PREDICTION")
logger.info("=" * 60)
logger.info("\nTo predict a custom customer, use:")
logger.info("""
from predict import predict_single

customer = {
    'person_age': 30,
    'person_gender': 'male',
    'person_education': 'Bachelor',
    'person_income': 75000,
    'person_emp_exp': 5,
    'person_home_ownership': 'RENT',
    'loan_amnt': 20000,
    'loan_intent': 'EDUCATION',
    'loan_int_rate': 11.5,
    'loan_percent_income': 0.27,
    'cb_person_cred_hist_length': 4,
    'credit_score': 650,
    'previous_loan_defaults_on_file': 'No'
}

result = predict_single(customer)
print(f"Default: {result['prediction']}")
print(f"Probability: {result['prob_default']:.2%}")
""")

logger.info("\n" + "=" * 80)
logger.info("✅ PREDICTIONS COMPLETED SUCCESSFULLY!")
logger.info("=" * 80)
logger.info(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")