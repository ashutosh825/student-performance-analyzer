"""Train and serialize the Random Forest; write reproducible evaluation metrics."""
import json

import joblib

from model import MODEL_PATH, ROOT, train


def main():
    model, report = train()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, metrics in report["models"].items():
        print(f"{name:20s} MAE={metrics['mae']:.2f} RMSE={metrics['rmse']:.2f} R²={metrics['r2']:.3f}")
    print(f"Model saved to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
