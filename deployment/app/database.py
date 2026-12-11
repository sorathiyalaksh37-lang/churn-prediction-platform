"""Transactional SQLite persistence, pagination, and retention management."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
import uuid

from app.config import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create predictions table and migrate columns safely if needed."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id TEXT NOT NULL,
                customer_label TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                input_json TEXT NOT NULL,
                churn_probability REAL NOT NULL,
                prediction TEXT NOT NULL,
                threshold REAL NOT NULL,
                risk_category TEXT NOT NULL,
                top_factors_json TEXT NOT NULL
            )
            """
        )
        # Ensure existing Phase 15 DBs get prediction_id column if upgrading in-place
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "prediction_id" not in existing_cols:
            conn.execute(
                "ALTER TABLE predictions ADD COLUMN prediction_id TEXT NOT NULL DEFAULT ''"
            )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    pred_uuid = row["prediction_id"] or f"legacy-{row['id']}"
    return {
        "id": row["id"],
        "prediction_id": pred_uuid,
        "customer_label": row["customer_label"],
        "created_at": row["created_at"],
        "source": row["source"],
        "input_data": json.loads(row["input_json"]),
        "churn_probability": row["churn_probability"],
        "prediction": row["prediction"],
        "threshold": row["threshold"],
        "risk_category": row["risk_category"],
        "top_factors": json.loads(row["top_factors_json"]),
    }


def save_predictions_batch(
    records: list[dict[str, Any]],
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Insert one or more prediction records atomically inside a single SQLite transaction."""
    init_db(db_path)
    if not records:
        return []

    conn = get_connection(db_path)
    saved_meta: list[dict[str, Any]] = []
    try:
        conn.execute("BEGIN")
        for rec in records:
            pred_uuid = rec.get("prediction_id") or str(uuid.uuid4())
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, customer_label, created_at, source, input_json,
                    churn_probability, prediction, threshold, risk_category, top_factors_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred_uuid,
                    rec["customer_label"],
                    rec["created_at"],
                    rec["source"],
                    json.dumps(rec["input_data"]),
                    rec["churn_probability"],
                    rec["prediction"],
                    rec["threshold"],
                    rec["risk_category"],
                    json.dumps(rec["top_factors"]),
                ),
            )
            saved_meta.append({"id": int(cur.lastrowid), "prediction_id": pred_uuid})
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return saved_meta


def list_predictions_paginated(
    *,
    page: int = 1,
    page_size: int = 20,
    risk_category: Optional[str] = None,
    search: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Fetch paginated prediction records newest-first with optional risk and search filters."""
    init_db(db_path)
    where_clauses: list[str] = []
    params: list[Any] = []

    if risk_category and risk_category in ("Low", "Medium", "High"):
        where_clauses.append("risk_category = ?")
        params.append(risk_category)

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        where_clauses.append("(customer_label LIKE ? OR input_json LIKE ?)")
        params.extend([pattern, pattern])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with get_connection(db_path) as conn:
        total = int(
            conn.execute(f"SELECT COUNT(*) FROM predictions {where_sql}", params).fetchone()[0]
        )
        offset = (page - 1) * page_size
        rows = conn.execute(
            f"SELECT * FROM predictions {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()

    total_pages = max(1, (total + page_size - 1) // page_size)
    return {
        "items": [_row_to_dict(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


def fetch_all_predictions(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Fetch all persisted predictions for server-side analytics aggregation."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return [_row_to_dict(row) for row in rows]


def delete_prediction_by_id(row_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete a single prediction record by numeric ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (row_id,))
        conn.commit()
        return cur.rowcount > 0


def delete_predictions_older_than(days: int, db_path: Path = DB_PATH) -> int:
    """Retention cleanup: delete prediction records older than `days` days."""
    init_db(db_path)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions WHERE created_at < ?", (cutoff,))
        conn.commit()
        return int(cur.rowcount)


def clear_predictions(db_path: Path = DB_PATH) -> int:
    """Delete all prediction records and return deleted count."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions")
        conn.commit()
        return int(cur.rowcount)
