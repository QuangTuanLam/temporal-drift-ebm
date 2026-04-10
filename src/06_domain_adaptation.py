import os
import time
import numpy as np
import pandas as pd
import joblib
import traceback
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from interpret.glassbox import ExplainableBoostingClassifier
import sys
import importlib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
pipeline = importlib.import_module("00_pipeline_utils")
feature_list = pipeline.FEATURES

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

def run():
    print("Loading BRFSS 2016 Train as Source Domain...")
    df16_train = pd.read_feather(os.path.join(DATA_DIR, "BRFSS_2016_MICE_Train.feather"))
    
    print("Loading NHANES 2016 + 2018 as Target Domain...")
    nhanes16 = pd.read_feather(os.path.join(DATA_DIR, "NHANES_2016_MICE.feather"))
    nhanes18 = pd.read_feather(os.path.join(DATA_DIR, "NHANES_2018_MICE.feather"))
    nhanes = pd.concat([nhanes16, nhanes18], axis=0).reset_index(drop=True)
    
    # Check features matching, NHANES is missing some, wait. MICE might have them all?
    # R9-3 bug says Cost_Barrier is imputed 100% in NHANES. So it should exist.
    
    print("Training Domain Classifier...")
    df16_dom = df16_train[feature_list].copy()
    df16_dom['DOMAIN'] = 0
    nhanes_dom = nhanes[feature_list].copy()
    nhanes_dom['DOMAIN'] = 1
    
    df_dom = pd.concat([df16_dom, nhanes_dom], axis=0)
    
    domain_ebm = ExplainableBoostingClassifier(
        interactions=0, max_bins=128, outer_bags=1, inner_bags=0, n_jobs=1, random_state=42
    )
    X_dom = df_dom[feature_list].values
    y_dom = df_dom['DOMAIN'].values
    domain_ebm.fit(X_dom, y_dom)
    
    # Evaluate domain classifier AUC on training set
    dom_preds = domain_ebm.predict_proba(X_dom)[:, 1]
    dom_auc = roc_auc_score(y_dom, dom_preds)
    print(f"Domain Classifier AUC: {dom_auc:.4f}")
    
    print("Computing Importance Weights (Density Ratio)...")
    p_nhanes = domain_ebm.predict_proba(df16_train[feature_list].values)[:, 1]
    eps = 1e-4
    p_nhanes = np.clip(p_nhanes, eps, 1 - eps)
    
    N16 = len(df16_train)
    NNH = len(nhanes)
    w_DA = (p_nhanes / (1.0 - p_nhanes)) * (N16 / NNH)
    
    print("Combining survey and DA weights + Truncation...")
    w_combined = df16_train['WEIGHT'].values * w_DA
    p99 = np.percentile(w_combined, 99)
    w_clipped = np.clip(w_combined, 0, p99)
    clipped_pct = (w_combined > p99).mean() * 100
    w_normalized = w_clipped * (NNH / w_clipped.sum())
    
    print(f"% Clipped at 99th percentile bounds: {clipped_pct:.2f}%")
    
    print("Training Master Domain-Adapted Model (matching baseline hyperparams)...")
    master_da_ebm = ExplainableBoostingClassifier(
        interactions=0, max_bins=1024, outer_bags=14, inner_bags=0, n_jobs=-1, random_state=42
    )
    master_da_ebm.fit(df16_train[feature_list].values, df16_train['Severe_Tooth_Loss'].values, sample_weight=w_normalized)
    
    joblib.dump(master_da_ebm, os.path.join(MODEL_DIR, "EBM_DomainAdapted_2016_FINAL.pkl"))
    
    print("Evaluating Domain-Adapted Model on NHANES (Zero-shot)...")
    X_test = nhanes[feature_list].values
    y_test = nhanes['Severe_Tooth_Loss'].values
    
    da_preds = master_da_ebm.predict_proba(X_test)[:, 1]
    da_auc = roc_auc_score(y_test, da_preds)
    da_brier = brier_score_loss(y_test, da_preds)
    
    # Calculate baseline predictions for comparison
    baseline_ebm = joblib.load(os.path.join(MODEL_DIR, "EBM_Baseline_2016.pkl"))
    base_preds = baseline_ebm.predict_proba(X_test)[:, 1]
    base_auc = roc_auc_score(y_test, base_preds)
    base_brier = brier_score_loss(y_test, base_preds)
    
    print(f"--- Domain Adaptation Metrics ---")
    print(f"Baseline AUC   : {base_auc:.4f}")
    print(f"DA Model AUC   : {da_auc:.4f}")
    print(f"Delta AUC      : {da_auc - base_auc:+.4f}")
    print(f"Baseline Brier : {base_brier:.4f}")
    print(f"DA Model Brier : {da_brier:.4f}")

if __name__ == '__main__':
    run()
