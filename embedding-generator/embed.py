"""
Embedding Generator — Step 3.
Reads high-pain posts from pain_scores, generates embeddings via Ollama
(nomic-embed-text), and stores them in the embeddings table for clustering.

Setup:
    cp .env.example .env
    ollama pull nomic-embed-text
    pip install -r requirements.txt
    python embed.py
"""

import os
import time
import requests
import psycopg
from pgvector.psycopg import register_vector
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL        = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL      = os.getenv("OLLAMA_MODEL", "nomic-embed-text")
POLL_INTERVAL_SECONDS = 120


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

CREATE_EXTENSION  = "CREATE EXTENSION IF NOT EXISTS vector;"

CREATE_EMBEDDINGS_TABLE = """
CREATE TABLE IF NOT EXISTS embeddings (
    id          SERIAL PRIMARY KEY,
    pain_id     INTEGER REFERENCES pain_scores(id) ON DELETE CASCADE,
    post_id     TEXT    REFERENCES posts(id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,
    vector      vector(768),
    created_at  TIMESTAMPTZ
);
"""


class Database:
    def __init__(self):
        self.conn = psycopg.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", "5432")),
            dbname=os.getenv("DB_NAME", "reddit_saas"),
            user=os.getenv("DB_USER", "reddit"),
            password=os.getenv("DB_PASSWORD", "reddit"),
        )
        self._enable_extension()   # must run before register_vector
        register_vector(self.conn)
        self._create_table()

    def _enable_extension(self):
        with self.conn.cursor() as cur:
            cur.execute(CREATE_EXTENSION)
        self.conn.commit()

    def _create_table(self):
        with self.conn.cursor() as cur:
            cur.execute(CREATE_EMBEDDINGS_TABLE)
        self.conn.commit()

    def get_unembedded_pain_scores(self) -> list[tuple]:
        """Returns (pain_id, post_id, pain_type, summary_pain, title) not yet embedded."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT ps.id, ps.post_id, ps.pain_type, ps.summary_pain, p.title
                FROM pain_scores ps
                JOIN posts p ON p.id = ps.post_id
                LEFT JOIN embeddings e ON e.pain_id = ps.id
                WHERE e.id IS NULL
                """
            )
            return cur.fetchall()

    def save_embedding(self, pain_id: int, post_id: str, vector: list[float]) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO embeddings (pain_id, post_id, model, vector, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (pain_id, post_id, OLLAMA_MODEL, vector, datetime.now(tz=timezone.utc)),
            )
        self.conn.commit()


# ---------------------------------------------------------------------------
# Embedding service
# ---------------------------------------------------------------------------

class EmbeddingService:
    def __init__(self, db: Database):
        self.db = db
        self.session = requests.Session()

    def _embed(self, text: str) -> list[float] | None:
        try:
            r = self.session.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": OLLAMA_MODEL, "prompt": text},
                timeout=30,
            )
            r.raise_for_status()
            return r.json()["embedding"]
        except Exception as e:
            print(f"  [ERROR] embedding failed: {e}")
            return None

    def run(self) -> tuple[int, int]:
        rows = self.db.get_unembedded_pain_scores()
        if not rows:
            print("  No new pain scores to embed.")
            return 0, 0

        print(f"  Embedding {len(rows)} pain scores...")
        attempted, saved = 0, 0
        for pain_id, post_id, pain_type, summary_pain, title in rows:
            # Combine the most semantically rich fields for a good embedding
            text = f"{pain_type}: {title}. {summary_pain}"
            vector = self._embed(text)
            attempted += 1
            if vector is None:
                continue
            self.db.save_embedding(pain_id, post_id, vector)
            saved += 1
            print(f"  [OK] pain_id={pain_id} | {text[:80]}…")

        return attempted, saved


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_loop() -> None:
    db      = Database()
    service = EmbeddingService(db)
    cycle   = 0

    while True:
        cycle += 1
        now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"\n{'=' * 72}")
        print(f"Embedding Generator  Cycle #{cycle}  —  {now}  (model: {OLLAMA_MODEL})")
        print(f"{'=' * 72}")

        attempted, saved = service.run()
        print(f"  Attempted: {attempted}  |  Saved: {saved}")

        print(f"\nNext run in {POLL_INTERVAL_SECONDS}s — press Ctrl+C to stop.")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_loop()
