"""Cluster unclassified questions locally, separately for each advisor."""

import re
from collections import Counter, defaultdict
from contextlib import closing

import numpy as np
import requests
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from FYP2.core import ollama
from FYP2.core.config import EMBED_MODEL
from FYP2.core.database import get_connection
from FYP2.services.voice.roman_urdu_service import contains_urdu_script, transliterate_urdu_to_roman


MIN_QUESTIONS = 6
DISPLAY_NAMES = {
    "grade": "Grades and scores",
    "credit": "Credit hours",
    "scheme": "Scheme of study",
    "scholarship": "Scholarships",
    "bus": "Bus service",
}
STOP_WORDS = ENGLISH_STOP_WORDS.union("""
    acha aap abhi agar apna apni bata batao bataen btao can course courses
    chahta chahiye details hai hain han hay hoon hota hoti how kar karna
    karun kaisay kaise kesay kia kitna kitni kon konsa konsay kya main mein
    mera mere meri mujhe muje please question sakta sakti semester student
    students subject subjects tell tum university want arid number roll name
""".split())


def clean_question(text, names):
    if contains_urdu_script(text):
        text = transliterate_urdu_to_roman(text)
    text = re.sub(r"\S+@\S+|https?://\S+|\S*\d\S*", " ", text.lower())
    words = re.findall(r"\b[a-z]{3,25}\b", text)
    aliases = {"grades": "grade", "score": "grade", "marks": "grade", "scholarships": "scholarship"}
    return " ".join(aliases.get(word, word) for word in words if word not in names and word not in STOP_WORDS)


def embeddings(questions):
    """Use the already installed Ollama embedding model on localhost only."""
    vectors = []
    try:
        for start in range(0, len(questions), 32):
            batch = questions[start:start + 32]
            response = ollama.post(
                "embed",
                json={"model": EMBED_MODEL, "input": ["clustering: " + q for q in batch]},
                timeout=60,
            )
            vectors.extend(response.json()["embeddings"])
        if len(vectors) == len(questions):
            return normalize(np.asarray(vectors))
    except (requests.RequestException, KeyError, TypeError, ValueError):
        pass
    return None


def discover_labels(questions):
    """Return suggested topics for distinct questions that share recurring terms."""
    if len(questions) < MIN_QUESTIONS:
        return {}, "waiting"

    vectors = embeddings(questions)
    method = "nomic-embed-text"
    if vectors is None:
        method = "tf-idf"
        vectors = TfidfVectorizer().fit_transform(questions)

    k = min(8, max(2, round(len(questions) ** 0.5)), len(questions) // 3)
    assignments = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(vectors)
    clusters = defaultdict(list)
    for question, group in zip(questions, assignments):
        clusters[group].append(question)

    labels = {}
    for members in clusters.values():
        # Each phrase votes once. Never use a full question or a unique word as a label.
        counts = Counter(word for q in members for word in set(q.split()))
        if len(members) < 2 or not counts:
            continue
        keyword = min(counts, key=lambda word: (-counts[word], word not in DISPLAY_NAMES, word))
        if counts[keyword] < 2:
            continue
        for question in members:
            if keyword in question.split():
                labels[question] = DISPLAY_NAMES.get(keyword, keyword.title())
    return labels, method


def discover_topics(db):
    with db.cursor() as cur:
        cur.execute("""
            SELECT cs.advisor_id, cm.message_id, cm.message_text
            FROM Chat_Message cm
            JOIN Chat_Session sess ON sess.session_id = cm.session_id
            JOIN Student s ON s.sid = sess.student_id
            JOIN Class_Section cs ON cs.section_id = s.section_id
            WHERE cm.sender = 'User' AND cm.topic = 'other' AND cs.advisor_id IS NOT NULL
            ORDER BY cm.message_id
        """)
        rows = cur.fetchall()
        if not rows:
            return 0
        cur.execute("SELECT name FROM Users")
        names = {word for row in cur.fetchall() for word in re.findall(r"[a-z]+", row["name"].lower())}
    db.commit()  # No open transaction while waiting for the local model.

    advisors = defaultdict(lambda: defaultdict(list))
    for row in rows:
        question = clean_question(row["message_text"], names)
        if question:
            advisors[row["advisor_id"]][question].append(row["message_id"])

    updates = []
    for questions in advisors.values():
        labels, method = discover_labels(sorted(questions))
        print(f"{method}: {len(questions)} distinct phrases, {len(set(labels.values()))} suggested topics")
        for question, label in labels.items():
            updates.extend((label, mid) for mid in questions[question])

    with db.cursor() as cur:
        cur.executemany("""
            UPDATE Chat_Message SET discovered_topic = %s
            WHERE message_id = %s AND sender = 'User' AND topic = 'other' AND discovered_topic IS NULL
        """, updates)
        changed = cur.rowcount
    db.commit()
    return changed


if __name__ == "__main__":
    with closing(get_connection()) as connection:
        print(f"Added suggested topics to {discover_topics(connection)} messages.")
