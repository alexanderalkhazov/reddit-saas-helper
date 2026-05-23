"""
AI Pain Filter — Step 2.
Reads unscored posts from PostgreSQL, scores them with Ollama (llama3.2:3b),
and stores only high-pain results in the pain_scores table.

Setup:
    cp .env.example .env
    ollama pull llama3.2:3b
    pip install -r requirements.txt
    python pain.py
"""

import os
import json
import time
import requests
import psycopg
from dataclasses import dataclass
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

HIGH_PAIN_MIN_URGENCY = 6   # urgency threshold to be saved as high-pain
POLL_INTERVAL_SECONDS = 120


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class PainScore:
    post_id: str
    is_real_pain: bool
    pain_type: str
    urgency: int
    money_pressure: int
    summary_pain: str
    scored_at: datetime


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

CREATE_PAIN_SCORES_TABLE = """
CREATE TABLE IF NOT EXISTS pain_scores (
    id             SERIAL PRIMARY KEY,
    post_id        TEXT REFERENCES posts(id) ON DELETE CASCADE,
    is_real_pain   BOOLEAN,
    pain_type      TEXT,
    urgency        INTEGER,
    money_pressure INTEGER,
    summary_pain   TEXT,
    scored_at      TIMESTAMPTZ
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
        self._create_table()

    def _create_table(self):
        with self.conn.cursor() as cur:
            cur.execute(CREATE_PAIN_SCORES_TABLE)
        self.conn.commit()

    def get_unscored_posts(self) -> list[tuple]:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.id, p.subreddit, p.title, p.body
                FROM posts p
                LEFT JOIN pain_scores ps ON ps.post_id = p.id
                WHERE ps.id IS NULL
                """
            )
            return cur.fetchall()

    def save_pain_score(self, ps: PainScore) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO pain_scores
                    (post_id, is_real_pain, pain_type, urgency, money_pressure, summary_pain, scored_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (ps.post_id, ps.is_real_pain, ps.pain_type,
                 ps.urgency, ps.money_pressure, ps.summary_pain, ps.scored_at),
            )
        self.conn.commit()


# ---------------------------------------------------------------------------
# Pain filter
# ---------------------------------------------------------------------------

PAIN_PROMPT = """\
You are a pain-point detector for a SaaS research tool.
Analyze the Reddit post below and respond ONLY with a valid JSON object — no markdown, no explanation.

Title: {title}
Subreddit: r/{subreddit}
Body: {body}

Return exactly this structure:
{{
  "is_real_pain": true | false,
  "pain_type": "founder_crisis" | "SaaS_issue" | "workflow_problem",
  "urgency": <integer 1-10>,
  "money_pressure": <integer 1-10>,
  "summary_pain": "<one sentence describing the core problem>"
}}

Rules:
- is_real_pain: true only if someone is genuinely struggling with a business or work problem
- pain_type: pick the single best fit
- urgency: how urgently they need a solution (10 = on fire right now)
- money_pressure: financial impact (10 = serious money being lost or at risk)
- summary_pain: one clear sentence, even if is_real_pain is false
"""


class PainFilterService:
    def __init__(self, db: Database):
        self.db = db
        self.session = requests.Session()

    def _score_post(self, post_id: str, subreddit: str, title: str, body: str) -> PainScore | None:
        prompt = PAIN_PROMPT.format(
            title=title,
            subreddit=subreddit,
            body=(body[:800] if body else "(no body)"),
        )
        try:
            r = self.session.post(
                f"{OLLAMA_URL}/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False, "format": "json"},
                timeout=60,
            )
            r.raise_for_status()
            raw = r.json().get("response", "{}")
            data = json.loads(raw)
        except Exception as e:
            print(f"  [ERROR] scoring {post_id}: {e}")
            return None

        try:
            return PainScore(
                post_id=post_id,
                is_real_pain=bool(data["is_real_pain"]),
                pain_type=str(data.get("pain_type", "unknown")),
                urgency=int(data.get("urgency", 0)),
                money_pressure=int(data.get("money_pressure", 0)),
                summary_pain=str(data.get("summary_pain", "")),
                scored_at=datetime.now(tz=timezone.utc),
            )
        except (KeyError, ValueError) as e:
            print(f"  [PARSE ERROR] {post_id}: {e} — raw: {raw[:200]}")
            return None

    def run(self) -> tuple[int, int]:
        posts = self.db.get_unscored_posts()
        if not posts:
            print("  No new posts to score.")
            return 0, 0

        print(f"  Scoring {len(posts)} posts...")
        scored, saved = 0, 0
        for post_id, subreddit, title, body in posts:
            result = self._score_post(post_id, subreddit, title, body)
            if result is None:
                continue
            scored += 1
            if result.is_real_pain and result.urgency >= HIGH_PAIN_MIN_URGENCY:
                self.db.save_pain_score(result)
                saved += 1
                print(
                    f"  [HIGH PAIN] r/{subreddit} | "
                    f"urgency={result.urgency} money={result.money_pressure} | "
                    f"{result.summary_pain}"
                )

        return scored, saved


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_loop() -> None:
    db     = Database()
    filter = PainFilterService(db)
    cycle  = 0

    while True:
        cycle += 1
        now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"\n{'=' * 72}")
        print(f"Pain Filter  Cycle #{cycle}  —  {now}  (model: {OLLAMA_MODEL})")
        print(f"{'=' * 72}")

        scored, saved = filter.run()
        print(f"  Scored: {scored}  |  High-pain saved: {saved}")

        print(f"\nNext run in {POLL_INTERVAL_SECONDS}s — press Ctrl+C to stop.")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_loop()
