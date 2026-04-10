import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Re-import pipeline utils from same dir
import sys
import importlib.util
utils_path = os.path.join(os.path.dirname(__file__), "00_pipeline_utils.py")
spec = importlib.util.spec_from_file_location("pipeline_utils", utils_path)
pipeline_utils = importlib.util.module_from_spec(spec)
sys.modules["pipeline_utils"] = pipeline_utils
spec.loader.exec_module(pipeline_utils)

CORE_VARS = pipeline_utils.CORE_VARS

DATA_RAW_DIR = r"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\BRFSS xAI"
DATA_CLEAN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))

NHANES_CYCLES = {
    2016: {'suffix_demo': 'DEMO_I', 'suffix_ohx': 'OHXDEN_I'},
    2018: {'suffix_demo': 'DEMO_J', 'suffix_ohx': 'OHXDEN_J'}
}

def extract_nhanes_cycle(year, cycle_info):
    print(f"\n--- Extracting NHANES {year} ---")
    
    n_cols_needed = ['SEQN', 'WTMEC2YR', 'WTMECPRP', 'SDMVSTRA', 'SDMVPSU', 'OHDEXSTS', 'OHDDESTS', 'DMDHHSIZ']
    for cat, vars in CORE_VARS.items():
        for v in vars:
            if v['nhanes'] and v['nhanes'] not in ['N/A', 'None']:
                n_cols_needed.append(v['nhanes'])
            
    tooth_cols = [f'OHX{str(i).zfill(2)}CTC' for i in range(1, 33)]
    n_cols_needed.extend(tooth_cols)
    
    # NHANES modules to join
    modules = ['DEMO', 'OHXDEN', 'DIQ', 'SMQ', 'MCQ', 'BMX', 'HIQ', 'HUQ', 'ALQ']
    suffix = cycle_info['suffix_demo'].replace('DEMO', '')
    
    df_merged = None
    for mod in modules:
        # Pre-pandemic has different prefix format
        if cycle_info['suffix_demo'] == 'P_DEMO':
            file_name = f"P_{mod}.xpt"
        else:
            file_name = f"{mod}{suffix}.xpt"
            
        path = os.path.join(DATA_RAW_DIR, file_name)
        if not os.path.exists(path):
            path_upper = os.path.join(DATA_RAW_DIR, file_name.replace('.xpt', '.XPT'))
            if os.path.exists(path_upper):
                path = path_upper
            else:
                continue
                
        mod_df = pd.read_sas(path, format='xport')
        if df_merged is None:
            df_merged = mod_df
        else:
            df_merged = pd.merge(df_merged, mod_df, on='SEQN', how='outer')
            
    if df_merged is None:
        return None
    
    # Filter valid cols
    valid_cols = [c for c in n_cols_needed if c in df_merged.columns]
    df_merged = df_merged[valid_cols]
    
    # Population Filters
    if 'RIDAGEYR' in df_merged.columns:
        df_merged = df_merged[df_merged['RIDAGEYR'] >= 18.0] # 18+ for Paper 2 (align with BRFSS)
        
    if 'OHDEXSTS' in df_merged.columns and 'OHDDESTS' in df_merged.columns:
        df_merged = df_merged[(df_merged['OHDEXSTS'] == 1.0) & (df_merged['OHDDESTS'] == 1.0)]
        
    # Weight
    df_merged['WEIGHT'] = df_merged['WTMEC2YR']
    
    # Outcome
    wisdom_teeth = ['OHX01CTC', 'OHX16CTC', 'OHX17CTC', 'OHX32CTC']
    primary_teeth = [tc for tc in tooth_cols if tc not in wisdom_teeth and tc in df_merged.columns]
    
    def count_missing_disease(row):
        count = 0
        for t in primary_teeth:
            val = row[t]
            if pd.notna(val):
                if isinstance(val, bytes):
                    val = val.decode('utf-8').strip()
                if val in ['E', 'P', 'R']:
                    count += 1
        return count
        
    df_merged['Missing_Teeth_Count'] = df_merged.apply(count_missing_disease, axis=1)
    df_merged['Severe_Tooth_Loss'] = np.where(df_merged['Missing_Teeth_Count'] >= 6, 1, 0)
    
    # Rename Predictors
    rename_dict = {v['nhanes']: v['name'] for cat, vars in CORE_VARS.items() for v in vars if v['nhanes'] and v['nhanes'] in df_merged.columns}
    df_merged.rename(columns=rename_dict, inplace=True)
    
    # Age Harmonization: Convert raw NHANES age (RIDAGEYR) to BRFSS _AGEG5YR categories
    if 'Age' in df_merged.columns:
        def map_age_to_ageg5yr(age):
            if pd.isna(age): return np.nan
            age = int(age)
            if age < 18: return np.nan
            elif age <= 24: return 1.0
            elif age <= 29: return 2.0
            elif age <= 34: return 3.0
            elif age <= 39: return 4.0
            elif age <= 44: return 5.0
            elif age <= 49: return 6.0
            elif age <= 54: return 7.0
            elif age <= 59: return 8.0
            elif age <= 64: return 9.0
            elif age <= 69: return 10.0
            elif age <= 74: return 11.0
            elif age <= 79: return 12.0
            else: return 13.0  # 80+
        
        df_merged['Age'] = df_merged['Age'].apply(map_age_to_ageg5yr)
        print(f"  Age harmonized to _AGEG5YR categories.")
        
    # BMI Harmonization: NHANES stores raw BMI (e.g., 29.4), BRFSS _BMI5 stores BMI * 100 (e.g., 2940)
    if 'BMI' in df_merged.columns:
        df_merged['BMI'] = df_merged['BMI'] * 100
        print(f"  BMI scaled x100 to match BRFSS _BMI5 encoding.")
        
    # Binge_Drinking: NHANES ALQ121 has different scale than BRFSS _RFBING5 (binary 1/2)
    # If present but wrong scale, or single-value, reset to NaN for MICE to seed from BRFSS priors
    if 'Binge_Drinking' in df_merged.columns:
        valid_brfss_codes = {1.0, 2.0}
        actual_vals = set(df_merged['Binge_Drinking'].dropna().unique())
        if not actual_vals.issubset(valid_brfss_codes):
            df_merged['Binge_Drinking'] = np.nan
            print(f"  Binge_Drinking: values {actual_vals} incompatible with BRFSS [1,2], reset to NaN for MICE.")
            
    # Smoking_Status: NHANES SMQ020 -> BRFSS _SMOKER3
    # SMQ020: 1=ever smoked 100+ cigs, 2=never, 7=refused, 9=don't know
    # Map: 1->3 (former), 2->4 (never), everything else -> NaN (MICE will impute)
    if 'Smoking_Status' in df_merged.columns:
        smoke_map = {1.0: 3.0, 2.0: 4.0}
        df_merged['Smoking_Status'] = df_merged['Smoking_Status'].map(smoke_map)
        n_mapped = df_merged['Smoking_Status'].notna().sum()
        print(f"  Smoking_Status recoded: ever(1)->former(3), never(2)->never(4). Mapped={n_mapped}, NaN={len(df_merged)-n_mapped}")

    # Education: NHANES DMDEDUC2 (1-5) -> BRFSS _EDUCAG (1-4)
    if 'Education' in df_merged.columns:
        edu_map = {1.0: 1.0, 2.0: 1.0, 3.0: 2.0, 4.0: 3.0, 5.0: 4.0}
        original_edu = df_merged['Education'].dropna().unique()
        if max(original_edu) >= 5.0:
            df_merged['Education'] = df_merged['Education'].map(edu_map)
            print(f"  Education collapsed from 5-level to 4-level BRFSS scheme.")
    
    # Income Harmonization
    if 'DMDHHSIZ' in df_merged.columns and 'Income' in df_merged.columns:
        hh_size = np.clip(df_merged['DMDHHSIZ'], 1, 8)
        base_poverty = 12060 + 4180 * (hh_size - 1)
        abs_income = df_merged['Income'] * base_poverty
        
        def map_bracket(inc):
            if pd.isna(inc): return np.nan
            if inc < 15000: return 1.0
            elif inc < 25000: return 2.0
            elif inc < 35000: return 3.0
            elif inc < 50000: return 4.0
            elif inc < 100000: return 5.0
            elif inc < 200000: return 6.0
            else: return 7.0
            
        df_merged['Income'] = abs_income.apply(map_bracket)
        
    # If a feature is entirely missing in this NHANES cycle, add it as NaN
    for feature in pipeline_utils.FEATURES:
        if feature not in df_merged.columns:
            df_merged[feature] = np.nan
            
    # Keep final columns
    final_cols = ['WEIGHT', 'Missing_Teeth_Count', 'Severe_Tooth_Loss'] + pipeline_utils.FEATURES
            
    df_final = df_merged[final_cols]
    return df_final


if __name__ == "__main__":
    for year, cycle_info in NHANES_CYCLES.items():
        out_path = os.path.join(DATA_CLEAN_DIR, f"NHANES_{year}_MICE.feather")
        if os.path.exists(out_path):
            print(f"Skipping {year}, already mapped and computed.")
            continue
            
        df = extract_nhanes_cycle(year, cycle_info)
        if df is not None:
            print(f"NHANES {year} Shape: {df.shape}")
            # Independent ZERO-LEAKAGE MICE iteration for NHANES!
            df_train, df_test = pipeline_utils.run_strict_mice_imputation(df, year, DATA_CLEAN_DIR, prefix="NHANES")
            mice_df = pd.concat([df_train, df_test], ignore_index=True)
            mice_df.to_feather(out_path)
            print(f"[OK] Saved NHANES_{year}_MICE.feather")
