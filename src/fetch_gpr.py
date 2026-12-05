import requests

GPR_URL = "https://www.matteoiacoviello.com/ai_gpr_files/ai_gpr_data_daily.csv"

try:
    r = requests.get(GPR_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    if len(r.content) < 10000:
        raise ValueError("File too small, probably not the Excel file")
    with open("data/raw/gpr_daily.xls", "wb") as f:
        f.write(r.content)
    print("GPR downloaded", len(r.content), "bytes")
except Exception as e:
    print("GPR download failed, keeping the old file:", e)