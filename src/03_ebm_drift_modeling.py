"""
03_ebm_drift_modeling.py

Executes Phase 3 of the Master Execution Plan: Model Drift Analysis.
1. Trains the 'Baseline' EBM on 2016 (using Optuna if enabled).
2. Naive Temporal Validation: Evaluates EBM-2016 on all future cohorts (2018, 2020, 2022, 2024) to quantify Silent Decay / Concept Drift.
3. Independent EBMs: Trains standalone EBMs per year to extract Shape Functions for Time-Lapse Drift Analysis.
"""

import os
import pandas as pd
import numpy as np
import time
import joblib
import logging

from sklearn.metrics import roc_auc_score, brier_score_loss

import importlib.util
spec = importlib.util.spec_from_file_location("pipeline_utils", os.path.join(os.path.dirname(__file__), "00_pipeline_utils.py"))
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
FEATURES = pipeline.FEATURES
train_ebm_model = pipeline.train_ebm_model

DATA_CLEAN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(MODEL_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(RESULTS_DIR, "Drift_Modeling_Log.txt"),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def evaluate_model(model, X_test, y_test, w_test=None):
    if w_test is not None:
        norm_weights = w_test * (len(w_test) / w_test.sum())
    else:
        norm_weights = np.ones(len(y_test))
        
    preds = model.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, preds, sample_weight=norm_weights)
    brier = brier_score_loss(y_test, preds, sample_weight=norm_weights)
    
    return auc, brier

def bootstrap_auc_ci(model, X_test, y_test, w_test, n_boots=200, seed=42):
    """Compute 95% bootstrap CI for AUC on a test set."""
    rng = np.random.RandomState(seed)
    n = len(y_test)
    aucs_boot = []
    for b in range(n_boots):
        idx = rng.choice(n, size=n, replace=True)
        X_b, y_b = X_test[idx], y_test[idx]
        w_b = w_test[idx] if w_test is not None else None
        try:
            if len(np.unique(y_b)) < 2:
                continue
            preds = model.predict_proba(X_b)[:, 1]
            if w_b is not None:
                w_norm = w_b * (len(w_b) / w_b.sum())
                auc_b = roc_auc_score(y_b, preds, sample_weight=w_norm)
            else:
                auc_b = roc_auc_score(y_b, preds)
            aucs_boot.append(auc_b)
        except:
            continue
    if len(aucs_boot) < 10:
        return (np.nan, np.nan)
    return (np.percentile(aucs_boot, 2.5), np.percentile(aucs_boot, 97.5))

def execute_drift_analysis():
    print("==================================================")
    print("PHASE 3 - SCRIPT 03: EBM DRIFT MODELING")
    print("==================================================")
    logging.info("Starting Phase 3 EBM Drift Analysis Loop.")
    
    years = [2016, 2018, 2020, 2022, 2024]
    
    # Check if 2024 exists, fallback to 2023 
    if not os.path.exists(os.path.join(DATA_CLEAN_DIR, f"BRFSS_2024_MICE_Train.feather")):
        if os.path.exists(os.path.join(DATA_CLEAN_DIR, f"BRFSS_2023_MICE_Train.feather")):
            years[4] = 2023
            
    print(f"Targeting years: {years}")
    
    # Load all Test sets
    test_data = {}
    for year in years:
        test_path = os.path.join(DATA_CLEAN_DIR, f"BRFSS_{year}_MICE_Test.feather")
        if os.path.exists(test_path):
            test_data[year] = pd.read_feather(test_path)
        else:
            msg = f"[CRITICAL] Test Data for {year} NOT FOUND! Run Phase 2 first."
            print(msg)
            logging.critical(msg)
            return

    # 1. Baseline Training on 2016
    baseline_year = years[0]
    print(f"\n--- 1. Training Baseline EBM on {baseline_year} ---")
    train_2016 = pd.read_feather(os.path.join(DATA_CLEAN_DIR, f"BRFSS_{baseline_year}_MICE_Train.feather"))
    X_train_base = train_2016[FEATURES].astype(float)
    y_train_base = train_2016['Severe_Tooth_Loss'].astype(int)
    w_train_base = train_2016['WEIGHT'].astype(float)
    
    # Train using pipeline utils (tune=False for speed initially, can flip to True for final run)
    start = time.time()
    ebm_base, base_params = train_ebm_model(X_train_base, y_train_base, weights=w_train_base, tune=False)
    print(f"Baseline EBM-{baseline_year} trained in {(time.time() - start)/60:.1f} mins.")
    joblib.dump(ebm_base, os.path.join(MODEL_DIR, f"EBM_Baseline_{baseline_year}.pkl"))
    
    # 2. Naive Temporal Validation
    print("\n--- 2. Naive Temporal Validation (Silent Decay) ---")
    drift_results = []
    
    for year in years:
        df_test = test_data[year]
        X_test = df_test[FEATURES].astype(float).values
        y_test = df_test['Severe_Tooth_Loss'].astype(int).values
        w_test = df_test['WEIGHT'].astype(float).values
        
        auc, brier = evaluate_model(ebm_base, X_test, y_test, w_test)
        auc_ci = bootstrap_auc_ci(ebm_base, X_test, y_test, w_test, n_boots=200)
        print(f"Validating Baseline EBM on {year} Cohort -> AUC: {auc:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}] | Brier: {brier:.4f}")
        logging.info(f"Drift Eval - Baseline on {year}: AUC={auc:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}], Brier={brier:.4f}")
        
        drift_results.append({
            'Eval_Year': year,
            'Model_Origin': f"Baseline_{baseline_year}",
            'AUC': auc,
            'AUC_CI_Lower': auc_ci[0],
            'AUC_CI_Upper': auc_ci[1],
            'Brier': brier
        })
        
    drift_df = pd.DataFrame(drift_results)
    drift_df.to_csv(os.path.join(RESULTS_DIR, "Temporal_Drift_Metrics.csv"), index=False)
    
    # 3. Independent EBMs (For Shape Function Time-Lapse)
    print("\n--- 3. Training Epoch EBMs for Concept Drift Isolation ---")
    for year in years[1:]: # Skip baseline since it's already trained
        print(f"Training Epoch EBM for {year}...")
        train_path = os.path.join(DATA_CLEAN_DIR, f"BRFSS_{year}_MICE_Train.feather")
        df_train = pd.read_feather(train_path)
        
        start = time.time()
        ebm_epoch, _ = train_ebm_model(
            df_train[FEATURES].astype(float),
            df_train['Severe_Tooth_Loss'].astype(int), 
            weights=df_train['WEIGHT'].astype(float), 
            tune=False
        )
        print(f"Epoch EBM-{year} trained in {(time.time() - start)/60:.1f} mins.")
        joblib.dump(ebm_epoch, os.path.join(MODEL_DIR, f"EBM_Epoch_{year}.pkl"))
        logging.info(f"Epoch EBM for {year} completed.")

    print("\nPhase 3 Drift Modeling Completed. Check Results folder.")

if __name__ == "__main__":
    execute_drift_analysis()
