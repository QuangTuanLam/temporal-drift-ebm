import os
import pandas as pd
import numpy as np
import joblib
import statsmodels.api as sm
from sklearn.metrics import log_loss
import sys
import importlib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
pipeline = importlib.import_module("00_pipeline_utils")
feature_list = pipeline.FEATURES

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

def compute_logloss(y_true, y_prob):
    eps = 1e-15
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return -(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))

def process_data(file_name, ebm, time_val, survey_val):
    df = pd.read_feather(os.path.join(DATA_DIR, file_name))
    X = df[feature_list].values
    y = df['Severe_Tooth_Loss'].values
    w = df['WEIGHT'].values
    
    # Predict
    prob = ebm.predict_proba(X)[:, 1]
    
    # Calculate individual log loss
    loss = compute_logloss(y, prob)
    
    # Create output dataframe
    df_out = pd.DataFrame({
        'LogLoss': loss,
        'Time': time_val,
        'Survey': survey_val,
        'Time_x_Survey': time_val * survey_val,
        'Weight': w
    })
    return df_out

def run():
    print("Loading Baseline 2016 EBM...")
    ebm = joblib.load(os.path.join(MODEL_DIR, "EBM_Baseline_2016.pkl"))
    
    print("Evaluating datasets...")
    # BRFSS 2016 (Time=0, Survey=0)
    # Using Test set to simulate out of sample eval, or Train+Test? 
    # Usually, DiD should measure drift, so we should test on population. The previous script (Temporal drift) used Test set. Let's use Test.
    df_brfss16 = process_data("BRFSS_2016_MICE_Test.feather", ebm, 0, 0)
    
    # BRFSS 2018 (Time=1, Survey=0)
    df_brfss18 = process_data("BRFSS_2018_MICE_Test.feather", ebm, 1, 0)
    
    # NHANES 2016 (Time=0, Survey=1)
    df_nhanes16 = process_data("NHANES_2016_MICE.feather", ebm, 0, 1)
    
    # NHANES 2018 (Time=1, Survey=1)
    df_nhanes18 = process_data("NHANES_2018_MICE.feather", ebm, 1, 1)
    
    print("Combining datasets...")
    df_master = pd.concat([df_brfss16, df_brfss18, df_nhanes16, df_nhanes18], axis=0).reset_index(drop=True)
    
    # Normalize weights inside each group to ensure equal contribution from each sample if N vastly different?
    # Actually survey weights are designed to be population-level representative. But we can normalize them to mean 1.0 within survey/year so N doesn't dominate WLS regression.
    for ((time_val, surv_val), group) in df_master.groupby(['Time', 'Survey']):
        idx = group.index
        w_norm = df_master.loc[idx, 'Weight']
        df_master.loc[idx, 'Weight'] = w_norm * (len(w_norm) / w_norm.sum())
    
    print("Running WLS Regression...")
    X_reg = df_master[['Time', 'Survey', 'Time_x_Survey']]
    X_reg = sm.add_constant(X_reg)
    y_reg = df_master['LogLoss']
    w_reg = df_master['Weight']
    
    # HW1 or HC1 robust standard errors as requested in prompt "HC1 robust standard errors"
    model = sm.WLS(y_reg, X_reg, weights=w_reg)
    result = model.fit(cov_type='HC1')
    
    print("\n--- DiD Regression Results ---")
    print(result.summary())
    
    b3 = result.params['Time_x_Survey']
    p3 = result.pvalues['Time_x_Survey']
    ci_lower = result.conf_int().loc['Time_x_Survey', 0]
    ci_upper = result.conf_int().loc['Time_x_Survey', 1]
    
    print("\n[KEY OUTPUT]")
    print(f"Beta_3 (DiD Interaction): {b3:.5f}")
    print(f"95% CI: [{ci_lower:.5f}, {ci_upper:.5f}]")
    print(f"P-value: {p3:.4g}")
    print(f"Algorithm Used: WLS with HC1 Robust Standard Errors on LogLoss")

if __name__ == '__main__':
    run()
