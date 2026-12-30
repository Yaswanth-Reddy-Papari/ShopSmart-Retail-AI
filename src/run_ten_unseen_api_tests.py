"""Step 4: Run exactly 10 independently authored unseen product samples against the live FastAPI backend.

NOTE: These 10 original examples are smoke/integration tests authored independently after model
development (NOT copied from the client training catalog and NOT an unbiased generalization estimate).
Results are recorded honestly without replacing or tuning failed cases.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import httpx

from src.config import METRICS_DIR, PROJECT_ROOT

# Exactly 10 original unseen product descriptions spanning diverse categories (mix of title-only & combined)
UNSEEN_TEN_SAMPLES = [
    {
        "sample_id": "UNSEEN-01",
        "product_title": "USB Type-C Multiport Hub 7-in-1",
        "description": "Aluminum docking adapter with HDMI 4K output, SD card reader, and power delivery charging.",
        "expected_category": "Electronics",
    },
    {
        "sample_id": "UNSEEN-02",
        "product_title": "Men's Merino Wool Crew Sweater",
        "description": "Lightweight breathable winter knitwear pullover with ribbed cuffs and regular fit.",
        "expected_category": "Fashion",
    },
    {
        "sample_id": "UNSEEN-03",
        "product_title": "Ceramic Pour-Over Coffee Dripper",
        "description": "Handcrafted ribbed brewing cone for single-cup morning filter coffee at home.",
        "expected_category": "Home & Kitchen",
    },
    {
        "sample_id": "UNSEEN-04",
        "product_title": "Introduction to Statistical Learning Paperback",
        "description": "University textbook covering regression, classification, trees, and practical exercises.",
        "expected_category": "Books",
    },
    {
        "sample_id": "UNSEEN-05",
        "product_title": "Hydrating Hyaluronic Acid Face Gel",
        "description": "Oil-free daily skincare gel moisturizer suitable for sensitive and combination skin.",
        "expected_category": "Beauty & Personal Care",
    },
    {
        "sample_id": "UNSEEN-06",
        "product_title": "Inflatable Stand-Up Paddleboard 10ft",
        "description": "All-around water sport board with adjustable paddle, hand pump, and travel backpack.",
        "expected_category": "Sports & Outdoors",
    },
    {
        "sample_id": "UNSEEN-07",
        "product_title": "Remote Control Dinosaur Figure",
        "description": "Walking battery-operated toy with sound effects and glowing eyes for kids ages 4+.",
        "expected_category": "Toys & Games",
    },
    {
        "sample_id": "UNSEEN-08",
        "product_title": "Infrared Forehead Fever Scanner",
        "description": "Quick non-contact clinical temperature gauge with LCD backlight for home care.",
        "expected_category": "Health & Wellness",
    },
    {
        "sample_id": "UNSEEN-09",
        "product_title": "Microfiber Car Wash Mitt Twin Pack",
        "description": "Scratch-free plush chenille gloves for washing vehicle paint, wheels, and windshields.",
        "expected_category": "Automotive",
    },
    {
        "sample_id": "UNSEEN-10",
        "product_title": "Silicone Lick Mat for Large Dogs",
        "description": "",
        "expected_category": "Pet Supplies",
    },
]


def main() -> None:
    base_url = "http://127.0.0.1:8000"
    err_log = PROJECT_ROOT / "outputs" / "metrics" / "_uvicorn_probe_err.log"
    err_f = err_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=err_f,
    )
    client = httpx.Client(trust_env=False, timeout=60.0)
    try:
        ready = False
        health_body = None
        for _ in range(90):
            time.sleep(0.5)
            try:
                r = client.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("model_loaded"):
                    health_body = r.json()
                    ready = True
                    break
            except Exception:
                pass
        if not ready:
            err_f.flush()
            tail = err_log.read_text(encoding="utf-8", errors="ignore")[-800:]
            raise RuntimeError(f"FastAPI server failed to start on port 8000. stderr:\n{tail}")

        rows = []
        correct = 0
        for item in UNSEEN_TEN_SAMPLES:
            payload = {"product_title": item["product_title"]}
            if item["description"]:
                payload["description"] = item["description"]
            t0 = time.perf_counter()
            resp = client.post(f"{base_url}/predict", json=payload)
            rt_ms = (time.perf_counter() - t0) * 1000.0
            body = resp.json()
            is_ok = (resp.status_code == 200) and (body["predicted_category"] == item["expected_category"])
            if is_ok:
                correct += 1
            rows.append({
                "sample_id": item["sample_id"],
                "product_title": item["product_title"],
                "input_mode": body.get("input_mode_used", ""),
                "expected_category": item["expected_category"],
                "predicted_category": body.get("predicted_category", ""),
                "confidence": body.get("confidence", ""),
                "manual_review_recommended": body.get("manual_review_recommended", ""),
                "inference_ms_server": body.get("inference_ms", ""),
                "http_roundtrip_ms": round(rt_ms, 2),
                "http_status": resp.status_code,
                "correct": is_ok,
            })

        # Write CSV
        csv_path = METRICS_DIR / "ten_unseen_api_tests.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        # Also probe core endpoints for API verification log
        ep_checks = {}
        for ep in ("/", "/health", "/categories", "/catalog?page=1&page_size=5", "/analytics/overview", "/analytics/categories", "/analytics/reviews", "/model/info", "/model/metrics", "/history"):
            er = client.get(f"{base_url}{ep}", timeout=5.0)
            ep_checks[ep] = er.status_code

        summary_lines = [
            "SHOPSMART RETAIL — LIVE FASTAPI DEPLOYMENT & 10 UNSEEN SAMPLE VERIFICATION",
            f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
            f"Backend Health: {json.dumps(health_body)}",
            f"Test Type: Independently authored smoke/integration tests (NOT unbiased client generalization accuracy).",
            f"Correct Predictions: {correct}/10 ({correct*10}%)",
            "",
            "Endpoint Status Checks:",
        ]
        for ep, code in ep_checks.items():
            summary_lines.append(f"  GET {ep:30s} -> HTTP {code}")
        summary_lines.append("")
        summary_lines.append("10 Unseen Sample Results (Honest, Unmodified):")
        for r in rows:
            mark = "PASS" if r["correct"] else "MISS"
            summary_lines.append(
                f"  {r['sample_id']} | {mark} | HTTP {r['http_status']} | {r['input_mode']:22s} "
                f"| exp={r['expected_category']:22s} | pred={r['predicted_category']:22s} "
                f"| conf={float(r['confidence'])*100:5.1f}% | srv={r['inference_ms_server']}ms"
            )
        ver_path = METRICS_DIR / "week4_api_verification.txt"
        ver_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        print("\n".join(summary_lines))
    finally:
        client.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        err_f.close()
        err_log.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
