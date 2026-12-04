"""Start the court viewer at http://localhost:8000.

    python scripts/serve_viewer.py                 # newest model (data/models/latest.txt)
    python scripts/serve_viewer.py --bundle data/models/bundle_2026-11-16_week.pkl
Frontend dev mode: cd viewer && npm run dev  (proxies /api to this server)
"""
import argparse
import os
from pathlib import Path

import uvicorn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", help="default: the model named in data/models/latest.txt")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if not a.bundle:
        models = Path(__file__).resolve().parent.parent / "data" / "models"
        a.bundle = models / (models / "latest.txt").read_text().strip()
    print(f"model: {a.bundle}")
    os.environ["NBASIM_BUNDLE"] = os.path.abspath(a.bundle)
    uvicorn.run("nbasim.viewer.server:app", host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
