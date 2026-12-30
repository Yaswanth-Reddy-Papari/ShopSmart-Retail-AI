"""Download the frozen Hugging Face encoder required by models/production_pipeline.joblib.

Usage:
    python scripts/fetch_encoder.py
"""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENCODER_REPO = "BAAI/bge-small-en-v1.5"
TARGET_DIR = PROJECT_ROOT / "models" / "encoders" / "bge-small-en-v1.5"


def main() -> None:
    weights_path = TARGET_DIR / "model.safetensors"
    if weights_path.exists() and weights_path.stat().st_size > 100_000_000:
        print(f"Encoder already present: {weights_path} ({weights_path.stat().st_size / 1e6:.1f} MB)")
        return

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {ENCODER_REPO} -> {TARGET_DIR} ...")
    snapshot_download(
        repo_id=ENCODER_REPO,
        local_dir=str(TARGET_DIR),
        ignore_patterns=["*.onnx*", "*.h5", "*.ot", "onnx/*", "openvino/*", "pytorch_model.bin"],
    )
    print("Encoder download complete.")


if __name__ == "__main__":
    main()
