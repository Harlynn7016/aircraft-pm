#!/usr/bin/env python3
"""Start the APMS web dashboard.

Usage:  python run_app.py [--port 5000] [--host 127.0.0.1]
If models are missing, the training pipeline is run first.
"""
import argparse
import sys

from apms import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the APMS web dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    needed = [config.MODEL_DIR / "apms_models.joblib", config.MODEL_DIR / "metrics.json",
              config.MODEL_DIR / "economics.json", config.DATA_DIR / "test_fleet.csv",
              config.DATA_DIR / "test_fleet_predictions.csv"]
    if not all(p.exists() for p in needed):
        print("Model artefacts not found - running the training pipeline first (about a minute) ...")
        import run_pipeline
        run_pipeline.main()

    from webapp import create_app
    app = create_app()
    print(f"\nAPMS dashboard running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    sys.exit(main())
