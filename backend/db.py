"""Minimal SQLite persistence for prediction history."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "prediction_history.sqlite3"


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                product_title TEXT NOT NULL,
                description TEXT,
                predicted_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                input_mode_used TEXT NOT NULL,
                manual_review_recommended INTEGER NOT NULL,
                model_id TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_prediction(
    *,
    product_title: str,
    description: str | None,
    predicted_category: str,
    confidence: float,
    input_mode_used: str,
    manual_review_recommended: bool,
    model_id: str,
    db_path: Path = DB_PATH,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                created_at, product_title, description, predicted_category,
                confidence, input_mode_used, manual_review_recommended, model_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                product_title,
                description,
                predicted_category,
                round(float(confidence), 6),
                input_mode_used,
                1 if manual_review_recommended else 0,
                model_id,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_history(limit: int = 50, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, product_title, description, predicted_category,
                   confidence, input_mode_used, manual_review_recommended, model_id
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "created_at": r["created_at"],
            "product_title": r["product_title"],
            "description": r["description"],
            "predicted_category": r["predicted_category"],
            "confidence": float(r["confidence"]),
            "input_mode_used": r["input_mode_used"],
            "manual_review_recommended": bool(r["manual_review_recommended"]),
            "model_id": r["model_id"],
        }
        for r in rows
    ]


def clear_history(db_path: Path = DB_PATH) -> int:
    if not db_path.exists():
        return 0
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions")
        conn.commit()
        return int(cur.rowcount)
