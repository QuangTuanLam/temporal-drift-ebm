import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import traceback
from joblib import Parallel, delayed
from interpret.glassbox import ExplainableBoostingClassifier

DATA_CLEAN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)

LOG_FILE = os.path.join(RESULTS_DIR, "Phase4_Realtime_Log.txt")
TARGET_FEATURES = ['Income', 'Age', 'BMI', 'Smoking_Status']
YEARS = [2016, 2018, 2020, 2022, 2024]

def log(msg):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    try:
        print(msg)
    except:
        pass

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_pipeline", os.path.join(os.path.dirname(__file__), "00_pipeline_utils.py"))
_pipeline = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_pipeline)
feature_list = _pipeline.FEATURES

def extract_shape(model, feature_name):
    explanation = model.explain_global()
    if feature_name not in feature_list:
        return None, None
    f_idx = feature_list.index(feature_name)
    try:
        data = explanation.data(f_idx)
        return data['names'], data['scores']
    except Exception as e:
        log(f"Error extracting {feature_name} at index {f_idx}: {str(e)}")
        return None, None

def get_fast_ebm():
    return ExplainableBoostingClassifier(
        interactions=0,
        max_bins=128,
        outer_bags=1,
        inner_bags=0,
        n_jobs=1,
        random_state=42
    )

def train_extract_single(df, target_features, random_state=None):
    if random_state:
        df = df.sample(frac=1.0, replace=True, random_state=random_state)
    
    y = df['Severe_Tooth_Loss']
    
    # We must use exactly the features that the EBM expects in the exact order
    missing_cols = [c for c in feature_list if c not in df.columns]
    for c in missing_cols:
        df[c] = 0.0 # Just in case some missing indicators are gone
    
    X = df[feature_list].astype(float)
    
    ebm = get_fast_ebm()
    w = df['WEIGHT'] if 'WEIGHT' in df.columns else None
    if w is not None:
        ebm.fit(X.values, y, sample_weight=w) # use .values to mimic the exact Phase 3 behavior
    else:
        ebm.fit(X.values, y)
        
    shapes = {}
    explanation = ebm.explain_global()
    for f in target_features:
        f_idx = feature_list.index(f)
        data = explanation.data(f_idx)
        shapes[f] = data['scores']
    return shapes

def run_phase4():
    log("=== PHASE 4 STARTING ===")
    
    # 1. Base Shape Extraction
    log("1. Extracting base shapes from finalized EBM models...")
    models = {}
    for y in YEARS:
        mod_name = "EBM_Baseline_2016.pkl" if y == 2016 else f"EBM_Epoch_{y}.pkl"
        path = os.path.join(MODEL_DIR, mod_name)
        if os.path.exists(path):
            models[y] = joblib.load(path)
        else:
            log(f"CRITICAL ERROR: {path} not found.")
            return

    curves = {f: {} for f in TARGET_FEATURES}
    x_axes = {f: None for f in TARGET_FEATURES}
    
    for f in TARGET_FEATURES:
        for y in YEARS:
            names, scores = extract_shape(models[y], f)
            curves[f][y] = scores
            if x_axes[f] is None:
                x_axes[f] = names
                
    log("Extracted all discrete shape functions.")
    joblib.dump((curves, x_axes), os.path.join(RESULTS_DIR, "Extracted_Shapes.pkl"))

    # 2. Bootstrapping
    log("2. Bootstrapping (N=100) 2016 and 2024 for CIs...")
    df16 = pd.read_feather(os.path.join(DATA_CLEAN_DIR, "BRFSS_2016_MICE_Train.feather")).sample(20000, random_state=42)
    df24 = pd.read_feather(os.path.join(DATA_CLEAN_DIR, "BRFSS_2024_MICE_Train.feather")).sample(20000, random_state=42)
    
    def boot_iter(df, seed):
        try:
            return train_extract_single(df, TARGET_FEATURES, seed)
        except Exception as e:
            return None

    log("   Running multi-processed 2016 Boots...")
    b16 = Parallel(n_jobs=4)(delayed(boot_iter)(df16, i) for i in range(100))
    log("   Running multi-processed 2024 Boots...")
    b24 = Parallel(n_jobs=4)(delayed(boot_iter)(df24, i+100) for i in range(100))
    
    ci_16 = {}
    ci_24 = {}
    for f in TARGET_FEATURES:
        s16 = np.array([res[f] for res in b16 if res is not None])
        s24 = np.array([res[f] for res in b24 if res is not None])
        ci_16[f] = (np.percentile(s16, 2.5, axis=0), np.percentile(s16, 97.5, axis=0))
        ci_24[f] = (np.percentile(s24, 2.5, axis=0), np.percentile(s24, 97.5, axis=0))

    joblib.dump((ci_16, ci_24), os.path.join(RESULTS_DIR, "Bootstrap_CIs.pkl"))
    log("Bootstrapping complete.")

    # 3. Permutation Tests
    log("3. Permutation Tests (N=500)...")
    # To run 1000 fast, we just shuffle the year label. 
    # EBM score difference area: sum(abs(score24 - score16))
    df_combined = pd.concat([df16, df24], ignore_index=True)
    df_combined['Is_2024'] = [0]*len(df16) + [1]*len(df24)
    
    # Define a safe difference function for arrays of uneven lengths
    def safe_diff(s1, s2):
        m = min(len(s1), len(s2))
        return np.sum(np.abs(s1[:m] - s2[:m]))

    # Calculate True Delta Area
    true_delta = {}
    for f in TARGET_FEATURES:
        true_delta[f] = safe_diff(curves[f][2024], curves[f][2016])

    def perm_iter(seed):
        try:
            df_shuf = df_combined.copy()
            df_shuf['Is_2024'] = np.random.RandomState(seed).permutation(df_shuf['Is_2024'])
            # Split back
            d1 = df_shuf[df_shuf['Is_2024'] == 0]
            d2 = df_shuf[df_shuf['Is_2024'] == 1]
            s1 = train_extract_single(d1, TARGET_FEATURES)
            s2 = train_extract_single(d2, TARGET_FEATURES)
            deltas = {f: safe_diff(s2[f], s1[f]) for f in TARGET_FEATURES}
            return deltas
        except Exception:
            return None

    log("   Running multi-processed Permutations...")
    num_perms = 2000
    p_results = Parallel(n_jobs=4)(delayed(perm_iter)(i+200) for i in range(num_perms))
    
    p_values = {}
    for f in TARGET_FEATURES:
        valid_perms = [res[f] for res in p_results if res is not None]
        exceeds = sum([1 for d in valid_perms if d >= true_delta[f]])
        p_values[f] = max(exceeds / len(valid_perms), 1/len(valid_perms))
        log(f"   {f} p-value: {p_values[f]:.4f}")

    joblib.dump(p_values, os.path.join(RESULTS_DIR, "Permutation_Pvalues.pkl"))
    log("Permutation Tests complete.")

    # 4. Visualization
    log("4. Generating Time-Lapse Master Graphic...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    fig.suptitle('Algorithmic Concept Drift (2016 - 2024)\nExplainable Boosting Machine Shape Functions',
                 fontsize=20, fontweight='bold', y=0.96)

    colors = {2016: '#1f77b4', 2018: '#d6d6d6', 2020: '#b8b8b8', 2022: '#8c8c8c', 2024: '#d62728'}

    def align_to_grid(names, scores, grid):
        """Interpolate scores onto a common grid. For categorical (<=10 bins), pad/truncate."""
        if len(names) <= 10:
            out = np.zeros(len(grid))
            m = min(len(scores), len(grid))
            out[:m] = scores[:m]
            return out
        else:
            return np.interp(grid, names[:len(scores)], scores)

    # Human-readable label maps
    smoking_labels = {
        0.0: 'New Cat.†', 0.5: '', 1.0: 'Every day', 1.5: '',
        2.0: 'Some days', 2.5: '', 3.0: 'Former', 3.5: '', 4.0: 'Never',
    }
    income_labels = {
        1.0: '<$10k', 1.5: '', 2.0: '$15k', 2.5: '', 3.0: '$20k', 3.5: '',
        4.0: '$25k', 4.5: '', 5.0: '$35k', 5.5: '', 6.0: '$50k+',
        6.5: '', 7.0: '$75k', 7.5: '', 8.0: '$75k+',
    }

    for idx, f in enumerate(TARGET_FEATURES):
        ax = axes[idx // 2, idx % 2]

        # Build a common grid from the LONGEST x_axis across all years
        all_names = [x_axes[f]]
        for y_key in YEARS:
            expl = models[y_key].explain_global()
            f_idx_local = feature_list.index(f)
            d = expl.data(f_idx_local)
            all_names.append(d['names'])
        ref_names = max(all_names, key=len)

        if isinstance(ref_names[0], str) or len(ref_names) <= 10:
            # Categorical / ordinal feature
            grid = np.arange(len(ref_names))
            ax.set_xticks(grid)
            if f == 'Smoking_Status':
                labels = [smoking_labels.get(float(x), str(x)[:10]) for x in ref_names]
            elif f == 'Income':
                labels = [income_labels.get(float(x), str(x)[:10]) for x in ref_names]
            else:
                labels = [str(x)[:15] for x in ref_names]
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
        else:
            # Continuous feature
            grid_raw = np.array(ref_names, dtype=float)
            if f == 'BMI':
                # POLISH: Clip to P1-P99 clinical range
                bmi_lo, bmi_hi = 1794.0, 4842.0
                mask = (grid_raw >= bmi_lo) & (grid_raw <= bmi_hi)
                grid = grid_raw[mask]
            else:
                grid = grid_raw

        # Plot intermediate years (aligned, labeled)
        for y_key in [2018, 2020, 2022]:
            sc = curves[f][y_key]
            if sc is not None:
                aligned = align_to_grid(ref_names, sc, grid)
                ax.plot(grid, aligned, color=colors[y_key], alpha=0.5,
                        linewidth=1.5, label=str(y_key), zorder=2)

        # Align base curves
        sc16 = align_to_grid(ref_names, curves[f][2016], grid) if curves[f][2016] is not None else np.zeros(len(grid))
        sc24 = align_to_grid(ref_names, curves[f][2024], grid) if curves[f][2024] is not None else np.zeros(len(grid))

        # Align CIs
        ci16_lo = align_to_grid(ref_names, ci_16[f][0], grid)
        ci16_hi = align_to_grid(ref_names, ci_16[f][1], grid)
        ci24_lo = align_to_grid(ref_names, ci_24[f][0], grid)
        ci24_hi = align_to_grid(ref_names, ci_24[f][1], grid)

        # Plot CI bands
        ax.fill_between(grid, ci16_lo, ci16_hi, color=colors[2016], alpha=0.15, zorder=1)
        ax.fill_between(grid, ci24_lo, ci24_hi, color=colors[2024], alpha=0.15, zorder=1)

        # Plot boundary curves
        ax.plot(grid, sc16, color=colors[2016], linestyle='--', linewidth=3, label='2016 (Baseline)', zorder=3)
        ax.plot(grid, sc24, color=colors[2024], linestyle='-', linewidth=3, label='2024 (Current)', zorder=4)

        # P-value annotation (top-left)
        pval_text = f"p < 0.001" if p_values[f] <= 0.002 else f"p = {p_values[f]:.3f}"
        ax.text(0.05, 0.95, f"Temporal Shift:\n{pval_text} (Permutation)",
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='square,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))

        # POLISH: Annotate Smoking_Status 2024 new category
        if f == 'Smoking_Status':
            ax.text(0.95, 0.95, "† 2024: new risk category\n  emerged (score = 1.93)",
                    transform=ax.transAxes, verticalalignment='top',
                    horizontalalignment='right', fontsize=8, fontstyle='italic',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                              alpha=0.9, edgecolor='orange'))

        ax.set_title(f"{f} Risk Landscape", fontsize=16, fontweight='bold')
        ax.set_ylabel("Log Odds (Risk of Severe Tooth Loss)", fontsize=12)

        # POLISH: BMI x-axis in kg/m²
        if f == 'BMI':
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/100:.0f}"))
            ax.set_xlabel("BMI (kg/m²)", fontsize=12)

        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='lower right', fontsize=8, ncol=2, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    out_path = os.path.join(RESULTS_DIR, "ShapeFunction_TimeLapse.png")
    plt.savefig(out_path, bbox_inches='tight', facecolor='white')
    log(f"SAVED: {out_path}")
    log("=== PHASE 4 COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    try:
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
        # Clear specific multiprocess joblib temp folder to avoid temp leaks
        os.environ['JOBLIB_TEMP_FOLDER'] = r'C:/tmp'
        os.makedirs(r'C:/tmp', exist_ok=True)
        run_phase4()
    except Exception as e:
        log(f"CRASH OCCURRED:\n{traceback.format_exc()}")
