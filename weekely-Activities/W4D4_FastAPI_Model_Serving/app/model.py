from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.pkl"

def load_model():
    """Load the trained Scikit-Learn model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run: python train/train_model.py"
        )
    return joblib.load(MODEL_PATH)
