import os
import requests
import pandas as pd

DATA_RAW_DIR = r"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Data_Raw\NHANES"
os.makedirs(DATA_RAW_DIR, exist_ok=True)

# NHANES Modules for Severe Tooth Loss (OHXDEN) and Weights (DEMO)
NHANES_URLS = {
    # 2015-2016 (Cycle I)
    "DEMO_I": "https://wwwn.cdc.gov/Nchs/Nhanes/2015-2016/DEMO_I.XPT",
    "OHXDEN_I": "https://wwwn.cdc.gov/Nchs/Nhanes/2015-2016/OHXDEN_I.XPT",
    # 2017-2018 (Cycle J)
    "DEMO_J": "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT",
    "OHXDEN_J": "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/OHXDEN_J.XPT",
    # 2017-March 2020 Pre-pandemic (Cycle P) -> Represents 2020 Control
    "P_DEMO": "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/P_DEMO.XPT",
    "P_OHXDEN": "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/P_OHXDEN.XPT"
}

def execute_nhanes_download():
    print("==================================================")
    print("PHASE 2 (MISSING) - NHANES CONTROL INGESTION")
    print("==================================================")
    
    for name, url in NHANES_URLS.items():
        xpt_path = os.path.join(DATA_RAW_DIR, f"{name}.XPT")
        if os.path.exists(xpt_path):
            print(f"[OK] {name} already exists.")
            continue
            
        print(f"[FETCHING] Downloading {name} from {url}...")
        try:
            response = requests.get(url, stream=True, timeout=30)
            if response.status_code == 200:
                with open(xpt_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"[SUCCESS] Saved {name}.XPT")
            else:
                print(f"[ERROR] HTTP {response.status_code}")
        except Exception as e:
            print(f"[EXCEPTION] {e}")

if __name__ == "__main__":
    execute_nhanes_download()
