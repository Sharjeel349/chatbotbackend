"""Prepare query trends on an existing installation."""

from contextlib import closing

from FYP2.core.database import get_connection
from FYP2.services.analytics.trend_service import prepare_topics


def backfill_message_topics():
    with closing(get_connection()) as db:
        return prepare_topics(db)


if __name__ == "__main__":
    print(f"Classified {backfill_message_topics()} student messages.")
