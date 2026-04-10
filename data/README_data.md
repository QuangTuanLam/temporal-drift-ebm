# Data Instructions

This folder is intended to store the downloaded raw datasets from the Centers for Disease Control and Prevention (CDC).

Due to size limitations and CDC data sharing policies, the datasets are not provided in this repository. Please follow these steps to reproduce the study data:

1. **BRFSS (Behavioral Risk Factor Surveillance System)**
   - Download the `.XPT` data files for years 2016, 2018, 2020, 2022, 2024.
   - Place them directly in `data/raw/` (e.g., `data/raw/LLCP2016.XPT`).
   - Official source: https://www.cdc.gov/brfss/

2. **NHANES (National Health and Nutrition Examination Survey)**
   - The script `src/01_b_download_nhanes.py` automates the download of NHANES datasets (2015-2016 and 2017-2018 cycles) via the CDC API.
   - Run the script and it will populate `data/raw/nhanes/`.

## Notice
Make sure you have enough disk space (~5GB) and RAM memory (~8GB+) before running the harmonization scripts.
