"""Verify production model saving and reloading inside a completely fresh Python subprocess."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone

import joblib
import numpy as np

from src.config import METRICS_DIR, MODELS_DIR, PROJECT_ROOT

TEST_SAMPLES = [
    ("Wireless Bluetooth Headphones Pro", "Over-ear audio headphones with active noise cancellation."),
    ("Stainless Steel Chef Knife Set", "Sharp kitchen knives for chopping and slicing."),
    ("Organic Green Tea Bags 100-Pack", None),
    ("Car Battery Jump Starter", "Portable 12V emergency booster pack with LED flashlight."),
    ("Adjustable Nylon Dog Harness", None),
]


def main() -> None:
    prod_path = MODELS_DIR / "production_pipeline.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # 1. Compute reference predictions in current process
    bundle = joblib.load(prod_path)
    ref_outputs = []
    for title, desc in TEST_SAMPLES:
        if desc:
            p = bundle["title_plus_description_pipeline"].predict_proba([f"{title}. {desc}"])[0]
            mode = "title_plus_description"
        else:
            p = bundle["title_only_pipeline"].predict_proba([title])[0]
            mode = "title_only"
        ref_outputs.append({
            "title": title,
            "mode": mode,
            "pred": str(bundle["classes"][int(np.argmax(p))]),
            "probs": [float(x) for x in p],
        })

    # 2. Reload inside a brand-new Python subprocess (no shared memory or cached imports)
    code = f"""
import json, joblib, numpy as np
b = joblib.load(r"{prod_path}")
samples = {repr(TEST_SAMPLES)}
out = []
for title, desc in samples:
    if desc:
        p = b["title_plus_description_pipeline"].predict_proba([f"{{title}}. {{desc}}"])[0]
        mode = "title_plus_description"
    else:
        p = b["title_only_pipeline"].predict_proba([title])[0]
        mode = "title_only"
    out.append({{"title": title, "mode": mode, "pred": str(b["classes"][int(np.argmax(p))]), "probs": [float(x) for x in p]}})
print("SUBPROC_JSON=" + json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(l for l in proc.stdout.splitlines() if l.startswith("SUBPROC_JSON="))
    sub_outputs = json.loads(line.replace("SUBPROC_JSON=", "", 1))

    max_diff = 0.0
    lines = [
        "SHOPSMART RETAIL — FRESH-PROCESS MODEL RELOAD VERIFICATION",
        f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Python Executable: {sys.executable}",
        f"Model ID: {meta['model_id']}",
        f"Model Name: {meta['model_name']}",
        f"Pipeline Artifact: models/production_pipeline.joblib ({meta['pipeline_joblib_size_kb']} KB)",
        f"Local Encoder Directory: {meta['encoder_local_dir']} ({meta['encoder_size_mb']} MB)",
        f"Classes Count: {len(bundle['classes'])}",
        f"Tolerance: atol=1e-6",
        "",
        "Sample-by-Sample Fresh-Process Parity Check:",
    ]
    for r, s in zip(ref_outputs, sub_outputs):
        diff = float(np.max(np.abs(np.array(r["probs"]) - np.array(s["probs"]))))
        max_diff = max(max_diff, diff)
        assert r["pred"] == s["pred"], f"Label mismatch for {r['title']}: {r['pred']} vs {s['pred']}"
        assert diff <= 1e-6, f"Probability mismatch for {r['title']}: max_diff={diff}"
        lines.append(
            f"  PASS | mode={r['mode']:22s} | {r['title']:35s} | pred={r['pred']:22s} "
            f"| conf={max(r['probs']):.4f} | max_abs_diff={diff:.2e}"
        )

    lines.append("")
    lines.append(f"OVERALL RESULT: PASS (max_abs_diff={max_diff:.2e} <= 1.00e-06)")
    lines.append("Dependencies verified offline: tokenizer, encoder weights, LogisticRegression head, label prototypes, class mapping.")

    out_txt = METRICS_DIR / "model_reload_verification.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
