"""Start the court viewer at http://localhost:8000.

    python scripts/serve_viewer.py --bundle data/models/bundle_2026-11-16_week.pkl
Frontend dev mode: cd viewer && npm run dev  (proxies /api to this server)
"""
import argparse
import os

import uvicorn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    os.environ["NBASIM_BUNDLE"] = os.path.abspath(a.bundle)
    uvicorn.run("nbasim.viewer.server:app", host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
