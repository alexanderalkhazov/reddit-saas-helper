"""
Reddit ingestion service — Step 1.
Uses Reddit's public JSON API (no API keys required).
Fetches posts every 2 minutes, stores them in PostgreSQL, and prints output.

Setup:
    cp .env.example .env
    docker compose up -d          # starts postgres + pgadmin
    pip install -r requirements.txt
    python reddit.py
"""

import os
import time
import requests
import psycopg
from dataclasses import dataclass, field
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://www.reddit.com"
HEADERS = {"User-Agent": "reddit-saas-helper/0.1"}

SUBREDDITS = [
    "entrepreneur",
    "startups",
    "SaaS",
    "smallbusiness",
    "marketing",
    "digitalmarketing",
    "webdev",
    "programming",
    "learnprogramming",
    "ProductManagement",
    "indiehackers",
    "growthhacking",
    "socialmedia",
    "SEO",
    "affiliatemarketing",
]

POSTS_PER_SUBREDDIT = 5
TOP_COMMENTS = 5
POLL_INTERVAL_SECONDS = 120
REQUEST_DELAY = 0.75


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class RedditComment:
    post_id: str
    text: str
    score: int


@dataclass
class RedditPost:
    id: str
    subreddit: str
    title: str
    body: str
    score: int
    created_at: datetime
    comments: list[RedditComment] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

CREATE_POSTS_TABLE = """
CREATE TABLE IF NOT EXISTS posts (
    id         TEXT PRIMARY KEY,
    subreddit  TEXT NOT NULL,
    title      TEXT NOT NULL,
    body       TEXT,
    score      INTEGER,
    created_at TIMESTAMPTZ
);
"""

CREATE_COMMENTS_TABLE = """
CREATE TABLE IF NOT EXISTS comments (
    id      SERIAL PRIMARY KEY,
    post_id TEXT REFERENCES posts(id) ON DELETE CASCADE,
    text    TEXT,
    score   INTEGER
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
        self._create_tables()

    def _create_tables(self):
        with self.conn.cursor() as cur:
            cur.execute(CREATE_POSTS_TABLE)
            cur.execute(CREATE_COMMENTS_TABLE)
        self.conn.commit()

    def save_posts(self, posts: list[RedditPost]) -> int:
        saved = 0
        with self.conn.cursor() as cur:
            for post in posts:
                cur.execute(
                    """
                    INSERT INTO posts (id, subreddit, title, body, score, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET score = EXCLUDED.score
                    """,
                    (post.id, post.subreddit, post.title, post.body, post.score, post.created_at),
                )
                cur.execute("DELETE FROM comments WHERE post_id = %s", (post.id,))
                if post.comments:
                    cur.executemany(
                        "INSERT INTO comments (post_id, text, score) VALUES (%s, %s, %s)",
                        [(c.post_id, c.text, c.score) for c in post.comments],
                    )
                saved += 1
        self.conn.commit()
        return saved


# ---------------------------------------------------------------------------
# Reddit ingestion
# ---------------------------------------------------------------------------

class RedditIngestionService:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    def _get(self, url: str, params: dict = None) -> dict | None:
        try:
            r = self.session.get(url, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"  [ERROR] GET {url}: {e}")
            return None

    def _fetch_comments(self, subreddit: str, post_id: str) -> list[RedditComment]:
        url = f"{BASE_URL}/r/{subreddit}/comments/{post_id}.json"
        data = self._get(url, params={"limit": TOP_COMMENTS, "sort": "top", "depth": 1})
        time.sleep(REQUEST_DELAY)

        if not data or len(data) < 2:
            return []

        comments = []
        for child in data[1]["data"]["children"]:
            c = child.get("data", {})
            if child.get("kind") != "t1":
                continue
            comments.append(RedditComment(
                post_id=post_id,
                text=c.get("body", ""),
                score=c.get("score", 0),
            ))
            if len(comments) >= TOP_COMMENTS:
                break

        return comments

    def _fetch_listing(self, subreddit_name: str, sort: str) -> list[RedditPost]:
        url = f"{BASE_URL}/r/{subreddit_name}/{sort}.json"
        data = self._get(url, params={"limit": POSTS_PER_SUBREDDIT})
        time.sleep(REQUEST_DELAY)

        if not data:
            return []

        posts = []
        for child in data["data"]["children"]:
            p = child["data"]
            post_id = p["id"]
            comments = self._fetch_comments(subreddit_name, post_id)
            posts.append(RedditPost(
                id=post_id,
                subreddit=p["subreddit"],
                title=p["title"],
                body=p.get("selftext", ""),
                score=p["score"],
                created_at=datetime.fromtimestamp(p["created_utc"], tz=timezone.utc),
                comments=comments,
            ))

        return posts

    def fetch_subreddit(self, subreddit_name: str) -> list[RedditPost]:
        seen: set[str] = set()
        posts: list[RedditPost] = []
        for sort in ("hot", "new"):
            for post in self._fetch_listing(subreddit_name, sort):
                if post.id not in seen:
                    seen.add(post.id)
                    posts.append(post)
        return posts

    def fetch_all(self) -> list[RedditPost]:
        all_posts: list[RedditPost] = []
        for name in SUBREDDITS:
            print(f"  Fetching r/{name}...")
            posts = self.fetch_subreddit(name)
            all_posts.extend(posts)
        return all_posts


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_post(post: RedditPost) -> None:
    divider = "─" * 72
    print(divider)
    print(f"[r/{post.subreddit}] {post.title}")
    print(f"Score: {post.score:,}  |  Created: {post.created_at.strftime('%Y-%m-%d %H:%M UTC')}")
    if post.body:
        preview = post.body[:300].replace("\n", " ")
        print(f"Body: {preview}{'…' if len(post.body) > 300 else ''}")
    if post.comments:
        print(f"Top {len(post.comments)} comment(s):")
        for i, c in enumerate(post.comments, 1):
            preview = c.text[:200].replace("\n", " ")
            print(f"  {i}. [{c.score:,}] {preview}{'…' if len(c.text) > 200 else ''}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_loop() -> None:
    db = Database()
    service = RedditIngestionService()
    cycle = 0

    while True:
        cycle += 1
        now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"\n{'=' * 72}")
        print(f"Cycle #{cycle}  —  {now}")
        print(f"{'=' * 72}")

        posts = service.fetch_all()
        saved = db.save_posts(posts)

        print(f"\nFetched & saved {saved} posts across {len(SUBREDDITS)} subreddits\n")
        for post in posts:
            print_post(post)

        print(f"\nNext run in {POLL_INTERVAL_SECONDS}s — press Ctrl+C to stop.")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_loop()
