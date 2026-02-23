"""
SoilHealth AI — run.py
"""
import sys
import os

# Add project root to path BEFORE anything else
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

print(f"[run.py] ROOT = {ROOT}")
print(f"[run.py] sys.path = {sys.path[:3]}")

# Verify utils and model are findable
try:
    from utils.health_scoring import evaluate
    print("[run.py] ✅ utils.health_scoring OK")
except Exception as e:
    print(f"[run.py] ❌ utils.health_scoring FAILED: {e}")

try:
    from model.inference import predict_score
    print("[run.py] ✅ model.inference OK")
except Exception as e:
    print(f"[run.py] ❌ model.inference FAILED: {e}")

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,   # reload=False avoids subprocess sys.path issues on Windows
    )