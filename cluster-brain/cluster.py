"""
Cluster Brain — Step 4.
Loads pain embeddings, clusters them with KMeans, then sends each cluster
to Ollama (qwen2.5:7b) to extract structured SaaS opportunities.

Setup:
    cp .env.example .env
    pip install -r requirements.txt
    python cluster.py
"""

import os
import json
import time
import requests
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL            = os.getenv("OLLAMA_URL", "http://localhost:11434")
PREFERRED_MODELS      = ["qwen2.5:7b", "llama3.2:7b", "deepseek-r1:7b", "llama3.2:3b"]
NUM_CLUSTERS          = int(os.getenv("NUM_CLUSTERS", "10"))
TOP_POSTS_PER_CLUSTER = int(os.getenv("TOP_POSTS_PER_CLUSTER", "5"))
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "300"))  # 5 min — clustering is heavy


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------

def pick_model() -> str:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        available = {m["name"] for m in r.json().get("models", [])}
        for model in PREFERRED_MODELS:
            if model in available:
                return model
    except Exception:
        pass
    return PREFERRED_MODELS[-1]


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

CREATE_OPPORTUNITIES_TABLE = """
CREATE TABLE IF NOT EXISTS saas_opportunities (
    id                SERIAL PRIMARY KEY,
    cluster_name      TEXT,
    core_problem      TEXT,
    target_user       TEXT,
    pain_intensity    INTEGER,
    money_pressure    INTEGER,
    why_it_matters    TEXT,
    root_cause        TEXT,
    opportunity_score INTEGER,
    execution_notes   TEXT,
    saas_ideas        JSONB,
    signals_detected  JSONB,
    post_ids          TEXT[],
    model             TEXT,
    created_at        TIMESTAMPTZ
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
        register_vector(self.conn)
        self._create_table()

    def _create_table(self):
        with self.conn.cursor() as cur:
            cur.execute(CREATE_OPPORTUNITIES_TABLE)
        self.conn.commit()

    def load_embeddings(self) -> list[dict]:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    e.id          AS embedding_id,
                    e.pain_id,
                    e.post_id,
                    e.vector,
                    ps.pain_type,
                    ps.urgency,
                    ps.money_pressure,
                    ps.summary_pain,
                    p.title,
                    p.body,
                    p.score       AS reddit_score,
                    p.subreddit
                FROM embeddings e
                JOIN pain_scores ps ON ps.id = e.pain_id
                JOIN posts p        ON p.id  = e.post_id
                ORDER BY e.id
                """
            )
            rows = cur.fetchall()
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in rows]

    def get_top_comments(self, post_id: str, limit: int = 3) -> list[str]:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT text FROM comments WHERE post_id = %s ORDER BY score DESC LIMIT %s",
                (post_id, limit),
            )
            return [r[0] for r in cur.fetchall()]

    def save_opportunity(self, result: dict, post_ids: list[str], model: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO saas_opportunities
                    (cluster_name, core_problem, target_user, pain_intensity,
                     money_pressure, why_it_matters, root_cause, opportunity_score,
                     execution_notes, saas_ideas, signals_detected, post_ids, model, created_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    result.get("cluster_name"),
                    result.get("core_problem"),
                    result.get("target_user"),
                    result.get("pain_intensity"),
                    result.get("money_pressure"),
                    result.get("why_it_matters"),
                    result.get("root_cause"),
                    result.get("opportunity_score"),
                    result.get("execution_notes"),
                    json.dumps(result.get("saas_opportunities", [])),
                    json.dumps(result.get("signals_detected", [])),
                    post_ids,
                    model,
                    datetime.now(tz=timezone.utc),
                ),
            )
        self.conn.commit()


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_embeddings(rows: list[dict], n_clusters: int) -> dict[int, list[dict]]:
    vectors = np.array([r["vector"] for r in rows], dtype=np.float32)
    vectors = normalize(vectors)  # cosine similarity via normalized L2

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = km.fit_predict(vectors)

    clusters: dict[int, list[dict]] = {}
    for label, row in zip(labels, rows):
        clusters.setdefault(int(label), []).append(row)
    return clusters


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_cluster_input(cluster_id: int, members: list[dict], db: Database) -> dict:
    top = sorted(members, key=lambda r: r["reddit_score"], reverse=True)[:TOP_POSTS_PER_CLUSTER]

    top_posts = []
    for m in top:
        comments = db.get_top_comments(m["post_id"])
        top_posts.append({
            "title": m["title"],
            "body": (m["body"] or "")[:500],
            "comments_summary": " | ".join(comments[:3]),
            "score": m["reddit_score"],
        })

    pain_summaries = [m["summary_pain"] for m in members if m["summary_pain"]]
    representative = max(members, key=lambda r: r["urgency"])

    return {
        "cluster_id": str(cluster_id),
        "top_posts": top_posts,
        "cluster_summary": " ".join(pain_summaries[:8])[:600],
        "representative_pain_text": representative["summary_pain"],
    }


# ---------------------------------------------------------------------------
# Ollama call
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """\
You are a SaaS opportunity extraction engine.
You ONLY receive precomputed vector clusters of Reddit pain signals.
Each cluster contains semantically similar user complaints.
Transform this pain cluster into monetizable software opportunities.
Return ONLY valid JSON — no markdown, no explanation.

INPUT:
{cluster_input}

Return ONLY this exact JSON structure:
{{
  "cluster_name": "",
  "core_problem": "",
  "target_user": "",
  "pain_intensity": 1-10,
  "money_pressure": 1-10,
  "why_it_matters": "",
  "root_cause": "",
  "saas_opportunities": [
    {{
      "idea_name": "",
      "one_sentence_description": "",
      "mvp_features": [],
      "what_it_replaces": "",
      "why_users_would_pay": "",
      "pricing_suggestion": ""
    }}
  ],
  "opportunity_score": 1-10,
  "signals_detected": [],
  "execution_notes": ""
}}"""


def analyze_cluster(cluster_input: dict, model: str) -> dict | None:
    prompt = PROMPT_TEMPLATE.format(cluster_input=json.dumps(cluster_input, indent=2))
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
            timeout=120,
        )
        r.raise_for_status()
        raw = r.json().get("response", "{}")
        return json.loads(raw)
    except Exception as e:
        print(f"  [ERROR] Ollama call failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_loop() -> None:
    db    = Database()
    model = pick_model()
    cycle = 0

    print(f"Using model: {model}")

    while True:
        cycle += 1
        now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"\n{'=' * 72}")
        print(f"Cluster Brain  Cycle #{cycle}  —  {now}")
        print(f"{'=' * 72}")

        rows = db.load_embeddings()
        if len(rows) < 2:
            print(f"  Not enough embeddings yet ({len(rows)}). Waiting...")
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        n_clusters = min(NUM_CLUSTERS, len(rows))
        print(f"  {len(rows)} embeddings → {n_clusters} clusters")

        clusters = cluster_embeddings(rows, n_clusters)

        for cluster_id, members in clusters.items():
            print(f"\n  Cluster {cluster_id} ({len(members)} posts) — analyzing...")
            cluster_input = build_cluster_input(cluster_id, members, db)
            result = analyze_cluster(cluster_input, model)

            if result is None:
                print(f"  [SKIP] Cluster {cluster_id} — no valid response")
                continue

            post_ids = [m["post_id"] for m in members]
            db.save_opportunity(result, post_ids, model)

            print(
                f"  [SAVED] {result.get('cluster_name', '?')} | "
                f"score={result.get('opportunity_score')} | "
                f"{result.get('core_problem', '')[:60]}"
            )

        print(f"\nNext run in {POLL_INTERVAL_SECONDS}s — press Ctrl+C to stop.")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_loop()
