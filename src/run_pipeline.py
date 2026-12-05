import subprocess
import sys

DAILY = ["fetch-fred.py", "fetch_portwatch.py", "fetch_gpr.py", "build_dataset.py",
         "regimes_vol.py", "scenarios.py", "risk_score.py", "score_latest.py"]
FULL = DAILY[:4] + ["model_shock.py"] + DAILY[4:]    # adds the slower backtest

steps = FULL if "--full" in sys.argv else DAILY

for s in steps:
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, f"src/{s}"], check=True)   # stop if a step fails

print("\nPipeline finished")