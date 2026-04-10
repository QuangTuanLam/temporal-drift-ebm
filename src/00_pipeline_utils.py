"""
00_pipeline_utils.py

Modular utility functions extracted from Paper 1 to support the 5-year 
temporal drift analysis in Paper 2.

Contains functions for:
1. Data Harmonization (BRFSS mapping - Dynamic Multi-Year Cross-Walk)
2. Zero-Leakage MICE Imputation (Independent per year)
3. Explainable Boosting Machine (EBM) Training & Optuna Tuning
"""

import os
import pandas as pd
import numpy as np
import warnings
import time
import joblib
import optuna

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)
pd.options.mode.chained_assignment = None

# ==========================================
# 1. VARIABLE MAPPING DEFINITIONS (DYNAMIC)
# ==========================================
CORE_VARS = {
    'Demographics': [
        {'name': 'Age', 'brfss': ['_AGEG5YR'], 'nhanes': 'RIDAGEYR'},
        {'name': 'Sex', 'brfss': ['SEXVAR', 'SEX1', 'SEX'], 'nhanes': 'RIAGENDR'},
        {'name': 'Marital', 'brfss': ['MARITAL'], 'nhanes': 'DMDMARTL'}
    ],
    'Socioeconomic': [
        {'name': 'Education', 'brfss': ['_EDUCAG'], 'nhanes': 'DMDEDUC2'},
        {'name': 'Income', 'brfss': ['_INCOMG1', 'INCOME3', 'INCOME2'], 'nhanes': 'INDFMPIR'},
        {'name': 'Insurance', 'brfss': ['_HLTHPLN', '_HLTHPL2', '_HLTHPL1', 'PRIMINS2', 'PRIMINS1', 'HLTHPLN1'], 'nhanes': 'HIQ011'}
    ],
    'Healthcare_Access': [
        {'name': 'Cost_Barrier', 'brfss': ['MEDCOST1', 'MEDCOST'], 'nhanes': None}
    ],
    'Health_Status': [
        {'name': 'General_Health', 'brfss': ['GENHLTH'], 'nhanes': 'HUQ010'},
        {'name': 'BMI', 'brfss': ['_BMI5'], 'nhanes': 'BMXBMI'}
    ],
    'Behaviors': [
        {'name': 'Smoking_Status', 'brfss': ['_SMOKER3'], 'nhanes': 'SMQ020'},
        {'name': 'Binge_Drinking', 'brfss': ['_RFBING6', '_RFBING5'], 'nhanes': 'ALQ121'}
    ],
    'Chronic_Conditions': [
        {'name': 'Diabetes', 'brfss': ['DIABETE4', 'DIABETE3'], 'nhanes': 'DIQ010'},
        {'name': 'Heart_Attack', 'brfss': ['CVDINFR4'], 'nhanes': 'MCQ160E'},
        {'name': 'Stroke', 'brfss': ['CVDSTRK3'], 'nhanes': 'MCQ160F'},
        {'name': 'Asthma', 'brfss': ['ASTHMA3'], 'nhanes': 'MCQ010'},
        {'name': 'Arthritis', 'brfss': ['HAVARTH4', 'HAVARTH3'], 'nhanes': 'MCQ160A'},
        {'name': 'Cancer', 'brfss': ['CHCOCNC1', 'CHCOCNCR'], 'nhanes': 'MCQ220'},
        {'name': 'Kidney', 'brfss': ['CHCKDNY2', 'CHCKDNY1', 'CHCKIDNY'], 'nhanes': 'MCQ160K'},
        {'name': 'COPD', 'brfss': ['CHCCOPD3', 'CHCCOPD2', 'CHCCOPD1'], 'nhanes': 'MCQ160O'}
    ]
}

FEATURES = [v['name'] for cat, vars in CORE_VARS.items() for v in vars]

# Stratification-only variables (NOT model features)
STRATIFICATION_VARS = {
    'Race_Ethnicity': ['_RACEGR3', '_IMPRACE', '_RACE_G1']
}

# ==========================================
# 2. BRFSS HARMONIZATION
# ==========================================
def load_and_harmonize_brfss(file_path, year):
    """
    Loads a BRFSS XPT file, extracts exactly the 19 core features,
    renames them to unified names, and creates the Severe_Tooth_Loss target.
    Handles dynamic CDC variable renaming across 2016-2024.
    """
    print(f"Loading and harmonizing BRFSS {year}...")
    
    b_cols = ['_LLCPWT', '_STSTR', '_PSU', 'RMVTETH4', 'RMVTETH3']
    # Also extract stratification-only variables (Race)
    for strat_name, strat_cols in STRATIFICATION_VARS.items():
        b_cols.extend(strat_cols)
    for cat, vars in CORE_VARS.items():
        for v in vars:
            b_cols.extend(v['brfss'])
            
    # Remove duplicates
    b_cols = list(set(b_cols))
            
    dfs = []
    chunk_iter = pd.read_sas(file_path, format='xport', iterator=True, chunksize=20000)
    for chunk in chunk_iter:
        valid_cols = [c for c in b_cols if c in chunk.columns]
        dfs.append(chunk[valid_cols])
        
    df = pd.concat(dfs, ignore_index=True)
    
    # Check tooth loss target explicitly
    if 'RMVTETH4' in df.columns:
        df.rename(columns={'RMVTETH4': 'RAW_TOOTH_LOSS'}, inplace=True)
    elif 'RMVTETH3' in df.columns:
        df.rename(columns={'RMVTETH3': 'RAW_TOOTH_LOSS'}, inplace=True)
    else:
        raise KeyError(f"Neither RMVTETH4 nor RMVTETH3 found in {year} Data!")
        
    # Standardize weights
    df.rename(columns={'_LLCPWT': 'WEIGHT', '_STSTR': 'STRATA', '_PSU': 'PSU'}, inplace=True)
    
    # Rename features based on dynamic lookup
    rename_dict = {}
    for cat, vars in CORE_VARS.items():
        for v in vars:
            found = False
            for raw_var in v['brfss']:
                if raw_var in df.columns:
                    rename_dict[raw_var] = v['name']
                    found = True
                    break
            if not found:
                print(f"[WARNING] Feature {v['name']} completely absent in {year}. Pad with NaNs.")
                df[v['name']] = np.nan
                
    df.rename(columns=rename_dict, inplace=True)
    
    # Harmonize stratification variables (not model features)
    for strat_name, strat_cols in STRATIFICATION_VARS.items():
        found_strat = False
        for raw_col in strat_cols:
            if raw_col in df.columns:
                df.rename(columns={raw_col: strat_name}, inplace=True)
                found_strat = True
                break
        if not found_strat:
            print(f"[WARNING] Stratification var {strat_name} absent in {year}. Pad with NaN.")
            df[strat_name] = np.nan
    
    # Define clinical outcome (Severe Tooth Loss)
    df['Severe_Tooth_Loss'] = np.where(df['RAW_TOOTH_LOSS'].isin([2.0, 3.0]), 1, 0)
    df = df[df['RAW_TOOTH_LOSS'].isin([1.0, 2.0, 3.0, 8.0])].copy()
    
    # Population gate
    df = df[df['Age'].between(1, 14)].copy()
    df['SURVEY_YEAR'] = int(year)
    
    print(f"Harmonized BRFSS {year} shape: {df.shape}")
    return df

# ==========================================
# 3. MICE IMPUTATION (PER-YEAR STRICT)
# ==========================================
def run_strict_mice_imputation(df, year, output_dir, prefix="BRFSS"):
    """
    Paper 2 Rule: MICE must be fit and transformed INDEPENDENTLY per year 
    to absolutely prevent multi-year data leakage.
    """
    print(f"\n[ANTI-LEAKAGE] Running Independent MICE Imputation for {year}...")
    np.random.seed(42)  # Ensure reproducible population priors
    
    tmp = df.copy()
    for col in FEATURES:
        if col in tmp.columns:
            tmp[col] = tmp[col].replace([7, 9, 77, 99, 777, 999], np.nan)
            tmp[col + '_Missing'] = tmp[col].isna().astype(int)
            
    df_train, df_test = train_test_split(
        tmp, test_size=0.20, random_state=42, stratify=tmp['Severe_Tooth_Loss']
    )
    
    fast_estimator = HistGradientBoostingRegressor(random_state=42)
    mice_imputer = IterativeImputer(
        estimator=fast_estimator,
        max_iter=30,            
        random_state=42,
        verbose=0,              
        tol=1e-2,               
        imputation_order='descending' 
    )
    
    start = time.time()
    print(f"  Fitting MICE on {year} Train (N={len(df_train)})...")
    
    # Handle totally missing padding
    train_features = df_train[FEATURES].copy()
    test_features = df_test[FEATURES].copy()
    
    # Handle 100% missing columns: fill with population-level priors
    # MICE cannot impute from zero information, so we seed with realistic values
    # drawn from the marginal distribution of the corresponding BRFSS feature
    brfss_priors = {
        'Cost_Barrier': {1.0: 0.10, 2.0: 0.90},      # ~10% report cost barrier
        'Binge_Drinking': {1.0: 0.87, 2.0: 0.13},     # ~13% binge drink
        'Smoking_Status': {1.0: 0.10, 2.0: 0.05, 3.0: 0.29, 4.0: 0.56},  # BRFSS proportions
    }
    for col in FEATURES:
        if train_features[col].isnull().all():
            if col in brfss_priors:
                probs = brfss_priors[col]
                vals = list(probs.keys())
                weights = list(probs.values())
                train_features[col] = np.random.choice(vals, size=len(train_features), p=weights)
                test_features[col] = np.random.choice(vals, size=len(test_features), p=weights)
                print(f"  [MICE] {col}: 100% missing, seeded with BRFSS population priors.")
            else:
                train_features[col] = 0
                test_features[col] = 0
                print(f"  [MICE] {col}: 100% missing, filled with 0 (no prior available).")
            
    mice_imputer.fit(train_features)
    df_train.loc[:, FEATURES] = mice_imputer.transform(train_features)
    df_test.loc[:, FEATURES] = mice_imputer.transform(test_features)
    
    categorical_features = [f for f in FEATURES if f not in ['BMI']]
    for col in categorical_features:
        if col in df_train.columns:
            df_train[col] = np.round(df_train[col])
            df_test[col] = np.round(df_test[col])
            
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, f"{prefix}_{year}_MICE_Train.feather")
    test_path = os.path.join(output_dir, f"{prefix}_{year}_MICE_Test.feather")
    df_train.reset_index(drop=True).to_feather(train_path)
    df_test.reset_index(drop=True).to_feather(test_path)
    
    print(f"MICE Pipeline for {year} completed in {(time.time() - start)/60:.1f} mins.")
    return df_train, df_test

# ==========================================
# 4. EBM TRAINING & TUNING
# ==========================================
def train_ebm_model(X_train, y_train, weights=None, tune=False, n_trials=30):
    if weights is not None:
        raw_weights = weights.values if hasattr(weights, 'values') else weights
        norm_weights = raw_weights * (len(raw_weights) / raw_weights.sum())
        w_np = norm_weights.astype(np.float64)
    else:
        w_np = np.ones(len(y_train), dtype=np.float64)
        
    if hasattr(X_train, 'values'):
        X_np = X_train.values.astype(np.float64)
    else:
        X_np = X_train.astype(np.float64)
    y_np = y_train.values.astype(np.int64) if hasattr(y_train, 'values') else y_train.astype(np.int64)
    
    if not tune:
        print("Training EBM with default parameters (Interactions Disabled for Pipeline Stability)...")
        ebm = ExplainableBoostingClassifier(random_state=42, n_jobs=1, interactions=0)
        ebm.fit(X_np, y_np, sample_weight=w_np)
        ebm.feature_names_in_ = np.array(FEATURES)
        ebm.term_names_ = [FEATURES[i] if i < len(FEATURES) else t for i, t in enumerate(ebm.term_names_)]
        return ebm, {}
        
    print(f"Running Optuna Bayesian Optimization (n_trials={n_trials})...")
    def objective(trial):
        params = {
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
            'max_leaves': trial.suggest_int('max_leaves', 2, 7),
            'interactions': trial.suggest_int('interactions', 5, 30),
            'max_bins': trial.suggest_categorical('max_bins', [256, 512]),
            'inner_bags': trial.suggest_categorical('inner_bags', [0, 5])
        }
        
        cv_aucs = []
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        for train_idx, val_idx in skf.split(X_np, y_np):
            X_tr, X_va = X_np[train_idx], X_np[val_idx]
            y_tr, y_va = y_np[train_idx], y_np[val_idx]
            w_tr, w_va = w_np[train_idx], w_np[val_idx]
            model = ExplainableBoostingClassifier(**params, random_state=42, n_jobs=1)
            model.fit(X_tr, y_tr, sample_weight=w_tr)
            preds = model.predict_proba(X_va)[:, 1]
            cv_aucs.append(roc_auc_score(y_va, preds, sample_weight=w_va))
        return np.mean(cv_aucs)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    
    best_ebm = ExplainableBoostingClassifier(**study.best_params, random_state=42, n_jobs=1)
    best_ebm.fit(X_np, y_np, sample_weight=w_np)
    best_ebm.feature_names_in_ = np.array(FEATURES)
    best_ebm.term_names_ = [FEATURES[i] if i < len(FEATURES) else t for i, t in enumerate(best_ebm.term_names_)]
    
    return best_ebm, study.best_params
