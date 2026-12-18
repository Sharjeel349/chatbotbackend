import logging

import psycopg2
from psycopg2.extras import RealDictCursor

from FYP2.core.config import DB_CONFIG


logger = logging.getLogger(__name__)


def get_connection():
    try:
        return psycopg2.connect(**DB_CONFIG, cursor_factory=RealDictCursor)
    except psycopg2.Error as exc:
        raise ConnectionError("Could not connect to the academic database") from exc


def get_db():
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def safe_rollback(db_conn) -> None:
    try:
        db_conn.rollback()
    except Exception:
        logger.exception("Database rollback failed")


def row_value(row, key: str, idx: int = 0, default=None):
    if not row:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        return row[idx]
    except (IndexError, TypeError, KeyError):
        return default
