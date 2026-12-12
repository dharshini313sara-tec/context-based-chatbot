"""
Context Chat - Smart Context Window-Based AI Chatbot (SINGLE FILE VERSION)
Python + Flask + Groq API + SQLite

HOW TO RUN (VS Code terminal)
  1. pip install flask groq python-dotenv
  2. Create a file named  .env  in the same folder as this file, with:
         GROQ_API_KEY=your_actual_groq_api_key
         GROQ_MODEL=openai/gpt-oss-20b
         FLASK_SECRET_KEY=any_long_random_text
         CONTEXT_WINDOW_LIMIT=20
  3. python new.py
  4. Open  http://127.0.0.1:5000  in Google Chrome.

Conversations are saved automatically in  instance/chat.db  (SQLite).
Get a free API key at https://console.groq.com  (API Keys).
"""
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from flask import (Blueprint, Flask, Response, abort, current_app, g, jsonify,
                   request, session)
from groq import (APIConnectionError, APIStatusError, APITimeoutError,
                  AuthenticationError, Groq, RateLimitError)
from werkzeug.exceptions import HTTPException


# ==========================================================================
# 1. CONFIGURATION (values come from the .env file)
# ==========================================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _int_env(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.getenv(name, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


class Config:
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    DATABASE = os.getenv("DATABASE_PATH", str(BASE_DIR / "instance" / "chat.db"))

    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    MAX_RESPONSE_TOKENS = _int_env("MAX_RESPONSE_TOKENS", 1024, 64, 8192)

    CONTEXT_WINDOW_LIMIT = _int_env("CONTEXT_WINDOW_LIMIT", 20, 1, 100)
    MAX_CONTEXT_TOKENS = _int_env("MAX_CONTEXT_TOKENS", 128000, 1000, 1000000)  # model context window
    MAX_MESSAGE_CHARS = 6000

    SYSTEM_PROMPT = os.getenv(
        "SYSTEM_PROMPT",
        "You are Context Chat, a friendly and knowledgeable assistant. "
        "Use the earlier messages in this conversation to give relevant, accurate, "
        "clear answers. Use Markdown for lists and code blocks when helpful.",
    )

    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "0") == "1"
    MAX_CONTENT_LENGTH = 2 * 1024 * 1024  # 2 MB (import files)


# ==========================================================================
# 2. DATABASE CONNECTION AND SCHEMA (SQLite)
# ==========================================================================
SCHEMA = """
CREATE TABLE IF NOT EXISTS Conversation (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT NOT NULL DEFAULT 'New chat',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS Message (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES Conversation(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_message_conversation ON Message (conversation_id, id);
CREATE TABLE IF NOT EXISTS UserSettings (
    id                   INTEGER PRIMARY KEY CHECK (id = 1),
    context_window_limit INTEGER NOT NULL,
    preferred_model      TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
"""


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_exc=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(app) -> None:
    """Create tables and the default settings row (safe to run on every start)."""
    path = app.config["DATABASE"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(SCHEMA)
        con.execute(
            "INSERT OR IGNORE INTO UserSettings "
            "(id, context_window_limit, preferred_model, updated_at) VALUES (1, ?, ?, ?)",
            (
                app.config["CONTEXT_WINDOW_LIMIT"],
                app.config["GROQ_MODEL"],
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        con.commit()
    finally:
        con.close()


# ==========================================================================
# 3. DATABASE QUERIES (conversations, messages, settings)
# ==========================================================================
DEFAULT_TITLE = "New chat"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _like(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


# ---------------------------------------------------------------- conversations
def create_conversation(db, title: str = DEFAULT_TITLE) -> dict:
    ts = now()
    cur = db.execute(
        "INSERT INTO Conversation (title, created_at, updated_at) VALUES (?, ?, ?)",
        (title, ts, ts),
    )
    db.commit()
    return get_conversation(db, cur.lastrowid)


def get_conversation(db, conversation_id: int):
    row = db.execute("SELECT * FROM Conversation WHERE id = ?", (conversation_id,)).fetchone()
    return dict(row) if row else None


def list_conversations(db, query: str | None = None) -> list[dict]:
    sql = (
        "SELECT c.*, (SELECT COUNT(*) FROM Message m WHERE m.conversation_id = c.id) "
        "AS message_count FROM Conversation c"
    )
    params: list = []
    if query:
        sql += (
            " WHERE c.title LIKE ? ESCAPE '\\' OR EXISTS (SELECT 1 FROM Message m "
            "WHERE m.conversation_id = c.id AND m.content LIKE ? ESCAPE '\\')"
        )
        params = [_like(query), _like(query)]
    sql += " ORDER BY c.updated_at DESC, c.id DESC"
    return [dict(r) for r in db.execute(sql, params).fetchall()]


def rename_conversation(db, conversation_id: int, title: str) -> None:
    db.execute("UPDATE Conversation SET title = ? WHERE id = ?", (title, conversation_id))
    db.commit()


def delete_conversation(db, conversation_id: int) -> bool:
    cur = db.execute("DELETE FROM Conversation WHERE id = ?", (conversation_id,))
    db.commit()
    return cur.rowcount > 0


def clear_messages(db, conversation_id: int) -> None:
    db.execute("DELETE FROM Message WHERE conversation_id = ?", (conversation_id,))
    db.execute("UPDATE Conversation SET updated_at = ? WHERE id = ?", (now(), conversation_id))
    db.commit()


# --------------------------------------------------------------------- messages
def add_message(db, conversation_id, role, content, created_at=None, commit=True) -> dict:
    ts = created_at or now()
    cur = db.execute(
        "INSERT INTO Message (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        (conversation_id, role, content, ts),
    )
    db.execute("UPDATE Conversation SET updated_at = ? WHERE id = ?", (now(), conversation_id))
    if commit:
        db.commit()
    row = db.execute("SELECT * FROM Message WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def get_messages(db, conversation_id: int) -> list[dict]:
    rows = db.execute(
        "SELECT * FROM Message WHERE conversation_id = ? ORDER BY id", (conversation_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def delete_message(db, message_id: int, commit=True) -> None:
    db.execute("DELETE FROM Message WHERE id = ?", (message_id,))
    if commit:
        db.commit()


# ---------------------------------------------------------------------- settings
def get_settings(db) -> dict:
    return dict(db.execute("SELECT * FROM UserSettings WHERE id = 1").fetchone())


def update_settings(db, context_window_limit=None, preferred_model=None) -> dict:
    current = get_settings(db)
    db.execute(
        "UPDATE UserSettings SET context_window_limit = ?, preferred_model = ?, "
        "updated_at = ? WHERE id = 1",
        (
            current["context_window_limit"] if context_window_limit is None else context_window_limit,
            current["preferred_model"] if preferred_model is None else preferred_model,
            now(),
        ),
    )
    db.commit()
    return get_settings(db)


# ==========================================================================
# 4. CONTEXT MANAGER (chooses which messages go to the AI)
# ==========================================================================
ROLES = ("user", "assistant")


def estimate_tokens(text: str) -> int:
    """Rough estimate (~4 characters per token). Good enough for budgeting."""
    return max(1, len(text or "") // 4)


@dataclass
class ContextResult:
    messages: list = field(default_factory=list)  # payload for the LLM (system first)
    included: int = 0          # previous messages kept in the context
    total: int = 0             # eligible previous messages stored
    est_tokens: int = 0

    @property
    def trimmed(self) -> bool:
        return self.included < self.total


def build_context(system_prompt, history, limit, max_tokens, new_message=None) -> ContextResult:
    """Select the most recent eligible messages.

    1. Drop empty / unsupported messages.
    2. Keep only the last `limit` messages (message-count window).
    3. Drop the oldest further if the estimated token budget is exceeded.
    The system prompt and the new user message are always included.
    """
    eligible = [
        m for m in history
        if m.get("role") in ROLES and (m.get("content") or "").strip()
    ]
    selected = eligible[-limit:] if limit > 0 else []

    fixed = estimate_tokens(system_prompt) + (estimate_tokens(new_message) if new_message else 0)
    while selected and fixed + sum(estimate_tokens(m["content"]) for m in selected) > max_tokens:
        selected.pop(0)

    payload = [{"role": "system", "content": system_prompt}]
    payload += [{"role": m["role"], "content": m["content"]} for m in selected]
    if new_message:
        payload.append({"role": "user", "content": new_message})

    return ContextResult(
        messages=payload,
        included=len(selected),
        total=len(eligible),
        est_tokens=sum(estimate_tokens(m["content"]) for m in payload),
    )


# ==========================================================================
# 5. GROQ API SERVICE
# ==========================================================================
log = logging.getLogger(__name__)
PLACEHOLDER_KEYS = {"", "your_actual_groq_api_key", "your_groq_api_key"}


class ChatServiceError(Exception):
    """An error whose message is safe to show to the user."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class GroqService:
    def __init__(self, api_key, model, max_tokens=1024, temperature=0.7, timeout=30.0):
        self.api_key = (api_key or "").strip()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self._client = None

    @property
    def is_configured(self) -> bool:
        return self.api_key not in PLACEHOLDER_KEYS

    def _get_client(self) -> Groq:
        if self._client is None:
            self._client = Groq(api_key=self.api_key, timeout=self.timeout, max_retries=1)
        return self._client

    def generate(self, messages: list, model: str | None = None) -> str:
        if not self.is_configured:
            raise ChatServiceError(
                "The Groq API key is not configured. Add GROQ_API_KEY to your .env "
                "file and restart the server.", 503)
        try:
            response = self._get_client().chat.completions.create(
                model=model or self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except AuthenticationError:
            raise ChatServiceError("The Groq API key was rejected. Please check GROQ_API_KEY in your .env file.", 503)
        except RateLimitError:
            raise ChatServiceError("Groq rate limit reached. Please wait a moment and try again.", 429)
        except APITimeoutError:
            raise ChatServiceError("The AI service took too long to respond. Please try again.", 504)
        except APIConnectionError:
            raise ChatServiceError("Could not reach the AI service. Check your internet connection.", 503)
        except APIStatusError as exc:
            log.warning("Groq API status error: %s", exc.status_code)
            if exc.status_code in (400, 404):
                raise ChatServiceError("The selected model is unavailable. Choose another model in Settings.", 502)
            raise ChatServiceError("The AI service had a problem. Please try again shortly.", 502)
        except Exception as exc:  # never leak internals
            log.exception("Unexpected Groq error: %s", type(exc).__name__)
            raise ChatServiceError("Something went wrong while contacting the AI service.", 502)

        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        if not text:
            raise ChatServiceError("The model returned an empty response. Please try again.", 502)
        return text


# ==========================================================================
# 6. CHAT SERVICE (SQLite -> context -> Groq -> SQLite)
# ==========================================================================
_in_flight: set[int] = set()
_guard = threading.Lock()


def _claim(conversation_id: int) -> None:
    """Prevent duplicate/parallel submissions for the same conversation."""
    with _guard:
        if conversation_id in _in_flight:
            raise ChatServiceError("Your previous message is still being processed.", 409)
        _in_flight.add(conversation_id)


def _release(conversation_id: int) -> None:
    with _guard:
        _in_flight.discard(conversation_id)


def validate_text(text, max_chars: int) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ChatServiceError("Please type a message before sending.", 400)
    text = text.strip()
    if len(text) > max_chars:
        raise ChatServiceError(f"Messages can be at most {max_chars} characters long.", 400)
    return text


def make_title(text: str, limit: int = 40) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def require_conversation(db, conversation_id: int) -> dict:
    conv = get_conversation(db, conversation_id)
    if not conv:
        raise ChatServiceError("Conversation not found.", 404)
    return conv


def _budget(cfg) -> int:
    """Prompt budget = model window minus room reserved for the answer."""
    return max(500, cfg["MAX_CONTEXT_TOKENS"] - cfg["MAX_RESPONSE_TOKENS"])


def describe_context(db, conversation_id: int, cfg) -> dict:
    """What the AI will remember on the next request (for the UI)."""
    settings = get_settings(db)
    history = get_messages(db, conversation_id)
    ctx = build_context(cfg["SYSTEM_PROMPT"], history,
                        settings["context_window_limit"], _budget(cfg))
    return {
        "total_saved": len(history),
        "included": ctx.included,
        "limit": settings["context_window_limit"],
        "trimmed": ctx.trimmed,
        "est_tokens": ctx.est_tokens,
        "max_tokens": cfg["MAX_CONTEXT_TOKENS"],
        "model": settings["preferred_model"],
    }


def send_message(db, groq, cfg, conversation_id: int, text) -> dict:
    text = validate_text(text, cfg["MAX_MESSAGE_CHARS"])
    conv = require_conversation(db, conversation_id)
    _claim(conversation_id)
    try:
        settings = get_settings(db)
        history = get_messages(db, conversation_id)
        ctx = build_context(cfg["SYSTEM_PROMPT"], history, settings["context_window_limit"],
                            _budget(cfg), new_message=text)
        reply = groq.generate(ctx.messages, model=settings["preferred_model"])

        user_msg = add_message(db, conversation_id, "user", text, commit=False)
        ai_msg = add_message(db, conversation_id, "assistant", reply)
        if not history and conv["title"] == DEFAULT_TITLE:
            rename_conversation(db, conversation_id, make_title(text))
        return {
            "user_message": user_msg,
            "assistant_message": ai_msg,
            "conversation": get_conversation(db, conversation_id),
            "context": describe_context(db, conversation_id, cfg),
        }
    finally:
        _release(conversation_id)


def regenerate(db, groq, cfg, conversation_id: int) -> dict:
    require_conversation(db, conversation_id)
    _claim(conversation_id)
    try:
        msgs = get_messages(db, conversation_id)
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or msgs[-2]["role"] != "user":
            raise ChatServiceError("There is no response to regenerate.", 400)
        settings = get_settings(db)
        ctx = build_context(cfg["SYSTEM_PROMPT"], msgs[:-2], settings["context_window_limit"],
                            _budget(cfg), new_message=msgs[-2]["content"])
        reply = groq.generate(ctx.messages, model=settings["preferred_model"])
        delete_message(db, msgs[-1]["id"], commit=False)
        ai_msg = add_message(db, conversation_id, "assistant", reply)
        return {
            "assistant_message": ai_msg,
            "conversation": get_conversation(db, conversation_id),
            "context": describe_context(db, conversation_id, cfg),
        }
    finally:
        _release(conversation_id)


# ==========================================================================
# 7a. ROUTES: CONVERSATIONS AND MESSAGES
# ==========================================================================
chat_bp = Blueprint("chat", __name__, url_prefix="/api")


def _clean_title(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChatServiceError("Please enter a conversation name.", 400)
    return " ".join(value.split())[:80]


@chat_bp.get("/conversations")
def list_conversations_view():
    q = request.args.get("q", "").strip()[:100]
    return jsonify(conversations=list_conversations(get_db(), q or None),
                   last_conversation_id=session.get("last_conversation_id"))


@chat_bp.post("/conversations")
def create_conversation_view():
    data = request.get_json(silent=True) or {}
    title = _clean_title(data["title"]) if data.get("title") else DEFAULT_TITLE
    return jsonify(conversation=create_conversation(get_db(), title)), 201


@chat_bp.get("/conversations/<int:cid>")
def get_conversation_view(cid):
    db = get_db()
    conv = require_conversation(db, cid)
    session["last_conversation_id"] = cid
    return jsonify(conversation=conv, messages=get_messages(db, cid),
                   context=describe_context(db, cid, current_app.config))


@chat_bp.patch("/conversations/<int:cid>")
def rename_conversation_view(cid):
    db = get_db()
    require_conversation(db, cid)
    title = _clean_title((request.get_json(silent=True) or {}).get("title"))
    rename_conversation(db, cid, title)
    return jsonify(conversation=get_conversation(db, cid))


@chat_bp.delete("/conversations/<int:cid>")
def delete_conversation_view(cid):
    db = get_db()
    require_conversation(db, cid)
    delete_conversation(db, cid)
    if session.get("last_conversation_id") == cid:
        session.pop("last_conversation_id", None)
    return jsonify(deleted=True)


@chat_bp.post("/conversations/<int:cid>/clear")
def clear_conversation_view(cid):
    db = get_db()
    require_conversation(db, cid)
    clear_messages(db, cid)
    return jsonify(cleared=True, context=describe_context(db, cid, current_app.config))


@chat_bp.post("/conversations/<int:cid>/messages")
def post_message_view(cid):
    data = request.get_json(silent=True) or {}
    result = send_message(
        get_db(), current_app.extensions["groq_service"], current_app.config, cid, data.get("content"))
    session["last_conversation_id"] = cid
    return jsonify(result), 201


@chat_bp.post("/conversations/<int:cid>/regenerate")
def regenerate_view(cid):
    return jsonify(regenerate(
        get_db(), current_app.extensions["groq_service"], current_app.config, cid))


# ==========================================================================
# 7b. ROUTES: CONTEXT SETTINGS
# ==========================================================================
settings_bp = Blueprint("settings", __name__, url_prefix="/api")
MODEL_RE = re.compile(r"^[A-Za-z0-9._:/\-]{1,80}$")


@settings_bp.get("/settings")
def get_settings_view():
    s = get_settings(get_db())
    s["api_configured"] = current_app.extensions["groq_service"].is_configured
    s["max_message_chars"] = current_app.config["MAX_MESSAGE_CHARS"]
    s["max_context_tokens"] = current_app.config["MAX_CONTEXT_TOKENS"]
    return jsonify(s)


@settings_bp.put("/settings")
def update_settings_view():
    data = request.get_json(silent=True) or {}
    limit, model = data.get("context_window_limit"), data.get("preferred_model")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ChatServiceError("Context window must be a whole number from 1 to 100.", 400)
    if model is not None:
        model = str(model).strip()
        if not MODEL_RE.match(model):
            raise ChatServiceError("Please enter a valid model name.", 400)
    s = update_settings(get_db(), limit, model)
    s["api_configured"] = current_app.extensions["groq_service"].is_configured
    return jsonify(s)


# ==========================================================================
# 7c. ROUTES: EXPORT AND IMPORT
# ==========================================================================
export_bp = Blueprint("export", __name__, url_prefix="/api")
MAX_IMPORT_CONVERSATIONS, MAX_IMPORT_MESSAGES = 200, 5000


def _slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", title).strip("-")[:40] or "conversation"


def _download(body: str, mimetype: str, filename: str) -> Response:
    return Response(body, mimetype=mimetype,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def _bundle(db, conv: dict) -> dict:
    msgs = get_messages(db, conv["id"])
    return {"title": conv["title"], "created_at": conv["created_at"], "updated_at": conv["updated_at"],
            "messages": [{"role": m["role"], "content": m["content"], "created_at": m["created_at"]} for m in msgs]}


def _who(role: str) -> str:
    return "You" if role == "user" else "Context Chat"


@export_bp.get("/conversations/<int:cid>/export")
def export_conversation_view(cid):
    db = get_db()
    conv = require_conversation(db, cid)
    data = _bundle(db, conv)
    fmt = request.args.get("format", "json").lower()
    name = _slug(conv["title"])
    if fmt == "json":
        payload = {"version": 1, "exported_at": now(), **data}
        return _download(json.dumps(payload, indent=2, ensure_ascii=False), "application/json", f"{name}.json")
    if fmt == "txt":
        lines = [conv["title"], "=" * len(conv["title"]), f"Exported: {now()}", ""]
        for m in data["messages"]:
            lines += [f"[{m['created_at']}] {_who(m['role'])}:", m["content"], ""]
        return _download("\n".join(lines), "text/plain", f"{name}.txt")
    if fmt in ("md", "markdown"):
        lines = [f"# {conv['title']}", "", f"*Exported {now()}*", ""]
        for m in data["messages"]:
            lines += [f"**{_who(m['role'])}** · {m['created_at']}", "", m["content"], "", "---", ""]
        return _download("\n".join(lines), "text/markdown", f"{name}.md")
    raise ChatServiceError("Unsupported export format. Use txt, json or md.", 400)


@export_bp.get("/export/all")
def export_all_view():
    db = get_db()
    payload = {"version": 1, "exported_at": now(),
               "conversations": [_bundle(db, c) for c in list_conversations(db)]}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return _download(json.dumps(payload, indent=2, ensure_ascii=False), "application/json",
                     f"context-chat-history-{stamp}.json")


def _valid_bundle(b) -> bool:
    return (isinstance(b, dict) and isinstance(b.get("messages"), list)
            and all(isinstance(m, dict) and m.get("role") in ("user", "assistant")
                    and isinstance(m.get("content"), str) and m["content"].strip() for m in b["messages"]))


@export_bp.post("/import")
def import_conversations_view():
    upload = request.files.get("file")
    if not upload:
        raise ChatServiceError("Please choose a JSON file to import.", 400)
    try:
        data = json.loads(upload.read().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ChatServiceError("That file is not valid JSON.", 400)
    bundles = data.get("conversations") if isinstance(data, dict) and "conversations" in data else [data]
    if not isinstance(bundles, list) or not bundles or len(bundles) > MAX_IMPORT_CONVERSATIONS \
            or not all(_valid_bundle(b) for b in bundles) \
            or sum(len(b["messages"]) for b in bundles) > MAX_IMPORT_MESSAGES:
        raise ChatServiceError("This file is not a valid Context Chat export.", 400)

    db, created = get_db(), []
    for b in bundles:
        title = " ".join(str(b.get("title") or DEFAULT_TITLE).split())[:80]
        conv = create_conversation(db, title)
        for m in b["messages"]:
            ts = m.get("created_at") if isinstance(m.get("created_at"), str) else None
            add_message(db, conv["id"], m["role"], m["content"], created_at=ts, commit=False)
        db.commit()
        created.append(conv["id"])
    return jsonify(imported=len(created), conversation_ids=created), 201


# ==========================================================================
# 8. FRONTEND (HTML, CSS, JavaScript served by Flask)
# ==========================================================================
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>Context Chat</title>
  <link rel="stylesheet" href="/assets/style.css">
</head>
<body>
<div class="app">
  <div class="overlay" id="overlay"></div>

  <aside class="sidebar" id="sidebar" aria-label="Sidebar">
    <div class="brand"><span class="logo">C</span><span>Context Chat</span></div>

    <button class="new-chat" id="newChatBtn" type="button">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
      New chat
    </button>
    <input class="search" id="searchInput" type="search" placeholder="Search conversations..." aria-label="Search conversations" autocomplete="off">

    <div class="section-label">Recent conversations</div>
    <ul class="conv-list" id="convList"></ul>
    <p class="empty" id="emptyConvs" hidden>No conversations yet. Start a new chat to begin.</p>

    <div class="divider"></div>
    <button class="settings-toggle" id="settingsToggle" type="button" aria-expanded="true" aria-controls="settingsCard">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="16" cy="6" r="2.2"/><path d="M3 6h11M18.2 6H21"/><circle cx="8" cy="12" r="2.2"/><path d="M3 12h2.8M10.2 12H21"/><circle cx="14" cy="18" r="2.2"/><path d="M3 18h8.8M16.2 18H21"/></svg>
      <span>Settings &amp; context</span><span class="toggle-sign" id="toggleSign">−</span>
    </button>

    <div class="settings-card" id="settingsCard">
      <label class="s-label" for="limitSelect">Context window</label>
      <select class="select" id="limitSelect">
        <option value="5">5 messages</option><option value="10">10 messages</option>
        <option value="20">20 messages</option><option value="30">30 messages</option>
        <option value="50">50 messages</option><option value="custom">Custom</option>
      </select>

      <div class="s-row"><label class="s-label" for="limitSlider">Custom limit</label><span class="s-value" id="limitLabel">20 messages</span></div>
      <input type="range" id="limitSlider" min="1" max="100" value="20">

      <div class="s-row"><span class="s-label">Context usage</span><span class="s-value" id="usageText">0 / 20 messages used</span></div>
      <div class="usage-bar"><div id="usageFill"></div></div>
      <p class="tiny" id="tokenText">Estimated prompt tokens: 0 / 128,000</p>

      <div class="s-row saved"><span>Messages saved</span><strong id="statTotal">0</strong></div>
      <p class="note ok" id="trimNote">All saved messages fit within the current context.</p>
      <p class="explain">Context window controls how many recent conversation messages the AI can use to understand your next question. The token count is an estimate based on the configured model; message count is not a token count.</p>

      <label class="s-label" for="modelInput">Groq model</label>
      <input class="text-input" type="text" id="modelInput" maxlength="80" spellcheck="false">
      <p class="tiny" id="apiStatus"></p>
    </div>

    <div class="sidebar-links">
      <a href="/api/export/all">Export all history</a>
      <button type="button" id="importBtn">Import chat (JSON)</button>
      <input type="file" id="importFile" accept="application/json,.json" hidden>
    </div>
  </aside>

  <main class="chat">
    <header class="chat-header">
      <button class="icon-btn menu-btn" id="menuBtn" type="button" aria-label="Open sidebar">☰</button>
      <h1 id="chatTitle" title="Click to rename">New chat</h1>
      <div class="header-actions">
        <span class="pill" id="modelPill">Groq</span>
        <details class="menu" id="exportMenu">
          <summary class="btn-outline">Export</summary>
          <div class="menu-list">
            <a id="exportTxt" href="#">Text (.txt)</a>
            <a id="exportJson" href="#">JSON (.json)</a>
            <a id="exportMd" href="#">Markdown (.md)</a>
          </div>
        </details>
        <button class="btn-text" id="clearBtn" type="button">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>
          Clear chat
        </button>
      </div>
    </header>

    <section class="messages" id="messages" aria-live="polite"></section>

    <form class="composer" id="composer" autocomplete="off">
      <div class="composer-box">
        <textarea id="input" rows="1" placeholder="Ask anything..." aria-label="Message"></textarea>
        <div class="composer-row">
          <span class="hint">Enter to send · Shift + Enter for a new line</span>
          <span class="composer-right">
            <span id="counter">0 / 6000</span>
            <button class="send-btn" id="sendBtn" type="submit" aria-label="Send message" disabled>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>
            </button>
          </span>
        </div>
      </div>
      <p class="disclaimer">Context Chat can make mistakes. Check important information.</p>
    </form>
  </main>
</div>

<dialog id="confirmDialog">
  <h3 id="confirmTitle">Are you sure?</h3>
  <p class="hint" id="confirmText"></p>
  <form method="dialog" class="dialog-actions">
    <button class="btn-outline" type="button" id="confirmCancel">Cancel</button>
    <button class="btn-danger" type="submit" value="ok" id="confirmOk">Confirm</button>
  </form>
</dialog>

<dialog id="renameDialog">
  <h3>Rename conversation</h3>
  <form method="dialog">
    <input class="text-input" id="renameInput" type="text" maxlength="80" required>
    <div class="dialog-actions">
      <button class="btn-outline" type="button" id="renameCancel">Cancel</button>
      <button class="btn-primary" type="submit" value="ok">Save</button>
    </div>
  </form>
</dialog>

<div class="toasts" id="toasts" aria-live="polite"></div>
<script src="/assets/chat.js"></script>
<script src="/assets/settings.js"></script>
</body>
</html>
"""

STYLE_CSS = r""":root{
  --side:#DBEAFE; --btn:#BFDBFE; --btn-hover:#93C5FD; --accent:#2563EB; --accent-dark:#1D4ED8; --fill:#60A5FA;
  --user:#EFF6FF; --user-b:#BFDBFE; --bot:#F3F4FA; --bot-b:#DBEAFE;
  --text:#1F2937; --muted:#6B7280; --border:#DBEAFE; --ok:#15803D; --warn:#B45309; --err:#DC2626;
  --font:Inter,"Segoe UI",Arial,sans-serif;
}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{font-family:var(--font);color:var(--text);background:#fff;font-size:15px;line-height:1.55;-webkit-font-smoothing:antialiased}
button,input,textarea,select{font:inherit;color:inherit}
button{cursor:pointer}
[hidden]{display:none!important}

.app{display:flex;height:100vh;height:100dvh;overflow:hidden}

/* ---------- sidebar ---------- */
.sidebar{width:318px;flex-shrink:0;background:var(--side);display:flex;flex-direction:column;gap:12px;padding:18px 14px;overflow-y:auto;z-index:30}
.brand{display:flex;align-items:center;gap:12px;font-size:20px;font-weight:700;padding:2px 4px 6px}
.logo{width:38px;height:38px;border-radius:11px;background:rgba(255,255,255,.55);display:grid;place-items:center;font-size:18px;font-weight:700}
.new-chat{display:flex;align-items:center;gap:12px;width:100%;border:0;border-radius:14px;background:var(--btn);padding:14px 16px;font-size:18px;font-weight:500;transition:background .15s}
.new-chat:hover{background:var(--btn-hover)}
.search{width:100%;padding:14px 14px;border:1px solid var(--border);border-radius:12px;background:#fff;outline:none;font-size:15px}
.search:focus,.text-input:focus,.select:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.16)}
.section-label{font-size:15px;font-weight:500;color:#374151;padding:6px 4px 0}
.divider{height:1px;background:rgba(31,41,55,.12)}
.empty{color:#4B5563;font-size:14px;margin:0;padding:0 4px}

.conv-list{list-style:none;margin:0;padding:0;max-height:26vh;min-height:0;overflow-y:auto;display:flex;flex-direction:column;gap:3px;flex-shrink:0}
.conv-item{display:flex;align-items:center;border-radius:10px;padding:1px}
.conv-item:hover{background:rgba(255,255,255,.55)}
.conv-item.active{background:#fff;box-shadow:inset 3px 0 0 var(--accent)}
.conv-open{flex:1;min-width:0;text-align:left;background:none;border:0;padding:8px 10px}
.conv-title{display:block;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.conv-date{display:block;font-size:12px;color:var(--muted)}
.conv-actions{display:none;gap:2px;padding-right:4px}
.conv-item:hover .conv-actions,.conv-item.active .conv-actions{display:flex}
.mini{background:none;border:0;border-radius:6px;padding:5px;color:#6B7280;display:grid;place-items:center}
.mini:hover{background:rgba(37,99,235,.14);color:var(--accent-dark)}

.settings-toggle{display:flex;align-items:center;gap:10px;background:none;border:0;padding:4px;font-size:16px;font-weight:500;width:100%;text-align:left}
.settings-toggle span:nth-child(2){flex:1}
.toggle-sign{font-size:20px;color:#4B5563}
.settings-card{background:#fff;border-radius:14px;padding:14px;display:flex;flex-direction:column;gap:7px;font-size:14px}
.settings-card[hidden]{display:none}
.s-label{font-size:14px;color:#374151;margin-top:6px}
.s-row{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.s-value{font-size:14px;color:#374151}
.s-row.saved{margin-top:8px;font-size:15px}
.s-row.saved strong{font-weight:600}
.select,.text-input{width:100%;padding:11px 12px;border:1px solid var(--border);border-radius:10px;background:#fff;outline:none}
.select{font-size:15px;padding:13px 12px}
input[type=range]{width:100%;accent-color:var(--accent);margin:2px 0 4px}
.usage-bar{height:9px;background:#E5E7EB;border-radius:999px;overflow:hidden}
#usageFill{height:100%;width:0;background:var(--fill);border-radius:999px;transition:width .25s}
.tiny{margin:0;font-size:12.5px;color:var(--muted)}
.note{margin:2px 0;font-size:13.5px}
.note.ok{color:var(--ok)}.note.warn{color:var(--warn)}
.explain{margin:4px 0;font-size:14px;line-height:1.5;color:#374151}
.sidebar-links{display:flex;flex-direction:column;align-items:flex-start;gap:2px;padding:0 4px 4px}
.sidebar-links a,.sidebar-links button{background:none;border:0;padding:5px 0;color:#1E3A5F;font-size:14px;text-decoration:none}
.sidebar-links a:hover,.sidebar-links button:hover{text-decoration:underline}

/* ---------- chat column ---------- */
.chat{flex:1;min-width:0;display:flex;flex-direction:column;background:#fff}
.chat-header{display:flex;align-items:center;gap:12px;padding:0 28px;height:66px;border-bottom:1px solid #E5E7EB;flex-shrink:0}
.chat-header h1{flex:1;min-width:0;margin:0;font-size:19px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chat-header h1.editable{cursor:text}
.header-actions{display:flex;gap:10px;align-items:center}
.pill{border:1px solid var(--bot-b);border-radius:999px;padding:5px 14px;font-size:14px;color:#4B5563;background:#fff}
.btn-outline{display:inline-block;list-style:none;border:1px solid #D1D5DB;border-radius:10px;background:#fff;padding:8px 16px;font-size:15px}
.btn-outline:hover{background:#EFF6FF}
summary.btn-outline::-webkit-details-marker{display:none}
summary:focus-visible,.btn-outline:focus-visible{outline:2.5px solid #1D4ED8;outline-offset:2px}
.btn-text{display:flex;align-items:center;gap:7px;background:none;border:0;padding:8px 10px;color:#374151;font-size:15px;border-radius:8px}
.btn-text:hover{background:#EFF6FF;color:var(--accent-dark)}
.btn-text:disabled{opacity:.45;cursor:not-allowed;background:none;color:#374151}
.btn-primary,.btn-danger{border:0;border-radius:10px;padding:9px 18px;font-weight:600;color:#fff}
.btn-primary{background:var(--accent)}.btn-primary:hover{background:var(--accent-dark)}
.btn-danger{background:var(--err)}
.menu{position:relative}
.menu.disabled summary{pointer-events:none;opacity:.45}
.menu summary{cursor:pointer}
.menu-list{position:absolute;right:0;top:112%;background:#fff;border:1px solid var(--border);border-radius:12px;box-shadow:0 10px 26px rgba(30,64,175,.12);min-width:170px;padding:5px;z-index:10}
.menu-list a{display:block;padding:9px 12px;border-radius:8px;color:var(--text);text-decoration:none;font-size:14.5px}
.menu-list a:hover{background:#EFF6FF}
.icon-btn{background:none;border:1px solid #D1D5DB;border-radius:8px;width:38px;height:38px}
.menu-btn{display:none}

.messages{flex:1;overflow-y:auto;padding:30px 28px 24px}
.thread,.welcome{max-width:980px;margin:0 auto}
.thread{display:flex;flex-direction:column;gap:26px}
.welcome{text-align:center;padding-top:10vh}
.welcome h2{font-size:28px;margin:0 0 8px}
.welcome p{color:var(--muted);margin:0 0 26px;font-size:16px}
.suggestions{display:flex;flex-wrap:wrap;gap:10px;justify-content:center}
.suggestion{background:#fff;border:1px solid var(--user-b);border-radius:999px;padding:10px 18px;font-size:15px}
.suggestion:hover{background:var(--user);border-color:var(--accent)}

.msg{display:flex;flex-direction:column;max-width:82%;animation:fade .18s ease-out}
.msg.user{align-self:flex-end;align-items:flex-end}
.msg.assistant{align-self:flex-start;align-items:flex-start}
.msg-head{display:flex;gap:9px;align-items:baseline;margin:0 4px 7px;font-size:14px}
.msg-name{font-weight:600}
.msg-time{color:var(--muted);font-size:13px}
.bubble{padding:13px 20px;border-radius:20px;font-size:16.5px;overflow-wrap:anywhere}
.user .bubble{background:var(--user);border:1px solid var(--user-b);white-space:pre-wrap}
.assistant .bubble{background:var(--bot);border:1px solid var(--bot-b)}
.bubble p{margin:0 0 10px}.bubble p:last-child{margin-bottom:0}
.bubble h2,.bubble h3,.bubble h4{margin:10px 0 6px;font-size:17px}
.bubble ul,.bubble ol{margin:6px 0 10px;padding-left:24px}
.bubble li{margin:3px 0}
.bubble code{background:rgba(31,41,55,.08);padding:1px 6px;border-radius:5px;font-family:Consolas,Menlo,monospace;font-size:14.5px}
.bubble pre{background:#1F1B24;color:#F3E8F0;border-radius:12px;padding:14px 16px;overflow-x:auto;margin:10px 0}
.bubble pre code{background:none;padding:0;color:inherit}
.bubble a{color:var(--accent-dark)}
.actions{display:flex;gap:14px;margin:6px 8px 0}
.link-btn{background:none;border:0;padding:0;color:var(--muted);font-size:14px}
.link-btn:hover{color:var(--accent-dark)}
.thinking{align-self:flex-start;color:var(--muted);display:flex;gap:5px;align-items:center;padding-left:6px}
.thinking i{width:7px;height:7px;border-radius:50%;background:var(--accent);animation:blink 1.2s infinite}
.thinking i:nth-child(3){animation-delay:.2s}.thinking i:nth-child(4){animation-delay:.4s}
.error-msg{align-self:stretch;background:#FEF2F2;border:1px solid #FECACA;color:var(--err);border-radius:14px;padding:11px 16px;font-size:14.5px}

.composer{padding:8px 28px calc(10px + env(safe-area-inset-bottom));flex-shrink:0;background:#fff}
.composer-box{max-width:972px;margin:0 auto;border:1.5px solid #BFDBFE;border-radius:22px;padding:14px 18px 10px;background:#fff;transition:border-color .15s,box-shadow .15s}
.composer-box:focus-within{border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.14)}
.composer textarea{display:block;width:100%;border:0;outline:0;resize:none;max-height:170px;min-height:30px;background:transparent;font-size:17px;line-height:1.5;padding:4px 0 10px}
.composer textarea::placeholder{color:#6B7280}
.composer-row{display:flex;justify-content:space-between;align-items:center;gap:12px}
.hint{font-size:13.5px;color:var(--muted)}
.composer-right{display:flex;align-items:center;gap:14px;font-size:14px;color:var(--muted)}
.composer-right .over{color:var(--err)}
.send-btn{width:42px;height:42px;border-radius:12px;border:0;background:var(--accent);color:#fff;display:grid;place-items:center;transition:background .15s}
.send-btn:hover:not(:disabled){background:var(--accent-dark)}
.send-btn:disabled{background:#DBEAFE;color:#1E3A5F;cursor:not-allowed}
.disclaimer{max-width:972px;margin:9px auto 0;text-align:center;font-size:13.5px;color:var(--muted)}

/* ---------- dialogs, toasts ---------- */
dialog{border:1px solid var(--border);border-radius:16px;padding:22px;width:min(440px,92vw);color:var(--text);background:#fff}
dialog::backdrop{background:rgba(30,64,175,.35)}
dialog h3{margin:0 0 6px;font-size:19px}
.hint.block,dialog .hint{color:var(--muted);margin:0 0 14px;font-size:14.5px}
.dialog-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:18px}
.toasts{position:fixed;right:18px;bottom:18px;display:flex;flex-direction:column;gap:8px;z-index:100}
.toast{background:#1F2937;color:#fff;padding:11px 18px;border-radius:12px;font-size:14px;box-shadow:0 8px 22px rgba(31,41,55,.25);animation:fade .2s}
.toast.success{background:var(--ok)}.toast.error{background:var(--err)}
.toast.hide{opacity:0;transition:opacity .35s}
.overlay{display:none}

@keyframes fade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
@keyframes blink{0%,80%,100%{opacity:.25}40%{opacity:1}}

@media (max-width:1024px){ .sidebar{width:290px} .chat-header{padding:0 18px} .messages{padding:24px 18px} .composer{padding:8px 18px calc(10px + env(safe-area-inset-bottom))} }
@media (max-width:768px){
  .menu-btn{display:block}
  .sidebar{position:fixed;inset:0 auto 0 0;width:min(320px,88vw);transform:translateX(-100%);transition:transform .2s}
  body.sidebar-open .sidebar{transform:none;box-shadow:0 0 34px rgba(30,64,175,.2)}
  body.sidebar-open .overlay{display:block;position:fixed;inset:0;background:rgba(30,64,175,.35);z-index:20}
  .chat-header{padding:0 12px;gap:8px}
  .chat-header h1{font-size:17px}
  .btn-text{font-size:0;gap:0;padding:8px}
  .messages{padding:18px 12px}
  .msg{max-width:94%}
  .bubble{font-size:16px;padding:11px 16px}
  .composer{padding:6px 10px calc(8px + env(safe-area-inset-bottom))}
  .conv-actions{display:flex}
  .icon-btn,.send-btn,.new-chat{min-height:42px}
  .welcome{padding-top:4vh}
}
@media (max-width:520px){ .hint{display:none} .composer-row{justify-content:flex-end} .pill{display:none} }
"""

CHAT_JS = r"""(() => {
  'use strict';
  const $ = (sel) => document.querySelector(sel);
  const MAX_CHARS = 6000;
  const ICON_EDIT = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h4L19 9l-4-4L4 16v4zM13 7l4 4"/></svg>';
  const ICON_X = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>';
  const state = { convs: [], current: null, messages: [], info: null, sending: false, error: null, search: '' };
  const els = {
    list: $('#convList'), empty: $('#emptyConvs'), messages: $('#messages'), title: $('#chatTitle'),
    input: $('#input'), send: $('#sendBtn'), counter: $('#counter'), search: $('#searchInput'),
  };

  // ------------------------------------------------------------------ helpers
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function toast(message, type = 'info') {
    const t = el('div', `toast ${type}`, message);
    $('#toasts').appendChild(t);
    setTimeout(() => t.classList.add('hide'), 3000);
    setTimeout(() => t.remove(), 3500);
  }
  async function api(path, { method = 'GET', body, form } = {}) {
    const opts = { method, headers: { 'X-Requested-With': 'fetch' } };
    if (body !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
    if (form) opts.body = form;
    let res;
    try { res = await fetch('/api' + path, opts); }
    catch { throw new Error('Cannot reach the server. Is Flask still running?'); }
    let data = {};
    try { data = await res.json(); } catch { /* non-JSON */ }
    if (!res.ok) throw new Error(data.error || 'Something went wrong. Please try again.');
    return data;
  }
  const fmtTime = (iso) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const fmtDate = (iso) => new Date(iso).toLocaleDateString([], { month: 'short', day: 'numeric' });

  function confirmBox(title, text, okLabel) {
    return new Promise((resolve) => {
      const d = $('#confirmDialog');
      $('#confirmTitle').textContent = title; $('#confirmText').textContent = text;
      $('#confirmOk').textContent = okLabel; d.returnValue = '';
      d.addEventListener('close', () => resolve(d.returnValue === 'ok'), { once: true });
      d.showModal();
    });
  }
  function promptName(current) {
    return new Promise((resolve) => {
      const d = $('#renameDialog'), input = $('#renameInput');
      input.value = current; d.returnValue = '';
      d.addEventListener('close', () => resolve(d.returnValue === 'ok' ? input.value.trim() : null), { once: true });
      d.showModal(); input.select();
    });
  }
  $('#confirmCancel').onclick = () => $('#confirmDialog').close('cancel');
  $('#renameCancel').onclick = () => $('#renameDialog').close('cancel');

  // ------------------------------------------------- safe Markdown rendering
  const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  function inline(s) {
    return s
      .replace(/`([^`\n]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>')
      .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  }
  function renderMarkdown(src) {
    const blocks = [];
    const text = esc(src).replace(/```[\w+-]*\n?([\s\S]*?)```/g, (_, code) => {
      blocks.push(`<pre><code>${code.replace(/\n$/, '')}</code></pre>`);
      return `\u0000${blocks.length - 1}\u0000`;
    });
    const out = []; let list = null, para = [];
    const flushPara = () => { if (para.length) { out.push(`<p>${para.join('<br>')}</p>`); para = []; } };
    const flushList = () => { if (list) { out.push(`</${list}>`); list = null; } };
    for (const line of text.split('\n')) {
      let m;
      if ((m = line.match(/^\u0000(\d+)\u0000$/))) { flushPara(); flushList(); out.push(blocks[+m[1]]); }
      else if ((m = line.match(/^(#{1,4})\s+(.*)$/))) { flushPara(); flushList(); const l = Math.min(m[1].length + 1, 4); out.push(`<h${l}>${inline(m[2])}</h${l}>`); }
      else if ((m = line.match(/^\s*[-*]\s+(.*)$/))) { flushPara(); if (list !== 'ul') { flushList(); out.push('<ul>'); list = 'ul'; } out.push(`<li>${inline(m[1])}</li>`); }
      else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) { flushPara(); if (list !== 'ol') { flushList(); out.push('<ol>'); list = 'ol'; } out.push(`<li>${inline(m[1])}</li>`); }
      else if (!line.trim()) { flushPara(); flushList(); }
      else { flushList(); para.push(inline(line)); }
    }
    flushPara(); flushList();
    return out.join('');
  }

  // ---------------------------------------------------------------- rendering
  function iconBtn(svg, label, handler) {
    const b = el('button', 'mini'); b.type = 'button'; b.title = label; b.setAttribute('aria-label', label);
    b.innerHTML = svg; b.onclick = (e) => { e.stopPropagation(); handler(); }; return b;
  }
  function renderConvs() {
    els.list.innerHTML = '';
    els.empty.hidden = state.convs.length > 0;
    els.empty.textContent = state.search ? 'No chats match your search.' : 'No conversations yet. Start a new chat to begin.';
    for (const c of state.convs) {
      const li = el('li', 'conv-item' + (state.current && state.current.id === c.id ? ' active' : ''));
      const open = el('button', 'conv-open'); open.type = 'button';
      open.append(el('span', 'conv-title', c.title), el('span', 'conv-date', fmtDate(c.updated_at)));
      open.onclick = () => openConv(c.id);
      const actions = el('div', 'conv-actions');
      actions.append(iconBtn(ICON_EDIT, 'Rename conversation', () => renameConv(c)),
                     iconBtn(ICON_X, 'Delete conversation', () => deleteConv(c)));
      li.append(open, actions); els.list.appendChild(li);
    }
  }

  function welcomeEl() {
    const w = el('div', 'welcome');
    w.append(el('h2', '', 'Hello! How can I help you today?'),
      el('p', '', 'I remember the recent messages in our conversation, so feel free to ask follow-up questions.'));
    const s = el('div', 'suggestions');
    ['Explain what a context window is', 'Help me plan a study schedule', 'Write a Python function to reverse a string', 'Give me tips for a college presentation']
      .forEach((q) => { const b = el('button', 'suggestion', q); b.type = 'button'; b.onclick = () => send(q); s.appendChild(b); });
    w.appendChild(s); return w;
  }

  function messageEl(m, isLastAssistant) {
    const row = el('div', `msg ${m.role}`);
    const head = el('div', 'msg-head');
    head.append(el('span', 'msg-name', m.role === 'user' ? 'You' : 'Context Chat'), el('span', 'msg-time', fmtTime(m.created_at)));
    const bubble = el('div', 'bubble');
    if (m.role === 'assistant') bubble.innerHTML = renderMarkdown(m.content); else bubble.textContent = m.content;
    row.append(head, bubble);
    if (m.role === 'assistant') {
      const actions = el('div', 'actions');
      const copy = el('button', 'link-btn', 'Copy'); copy.type = 'button';
      copy.onclick = async () => { await copyText(m.content); copy.textContent = 'Copied'; setTimeout(() => { copy.textContent = 'Copy'; }, 1500); };
      actions.appendChild(copy);
      if (isLastAssistant) {
        const regen = el('button', 'link-btn', 'Regenerate'); regen.type = 'button';
        regen.onclick = regenerate; actions.appendChild(regen);
      }
      row.appendChild(actions);
    }
    return row;
  }

  function renderMessages() {
    const box = els.messages; box.innerHTML = '';
    if (!state.current || (!state.messages.length && !state.sending && !state.error)) {
      box.appendChild(welcomeEl());
    } else {
      const thread = el('div', 'thread');
      const last = state.messages.length - 1;
      state.messages.forEach((m, i) => thread.appendChild(messageEl(m, i === last && m.role === 'assistant' && !state.sending)));
      if (state.sending) {
        const t = el('div', 'thinking'); t.append(el('span', '', 'Thinking'), el('i'), el('i'), el('i')); thread.appendChild(t);
      }
      if (state.error) thread.appendChild(el('div', 'error-msg', state.error));
      box.appendChild(thread);
    }
    box.scrollTop = box.scrollHeight;
  }

  function renderHeader() {
    const has = !!state.current;
    els.title.textContent = has ? state.current.title : 'New chat';
    els.title.classList.toggle('editable', has);
    $('#clearBtn').disabled = !has || !state.messages.length;
    const menu = $('#exportMenu');
    menu.classList.toggle('disabled', !has); if (!has) menu.open = false;
    if (has) {
      const id = state.current.id;
      $('#exportTxt').href = `/api/conversations/${id}/export?format=txt`;
      $('#exportJson').href = `/api/conversations/${id}/export?format=json`;
      $('#exportMd').href = `/api/conversations/${id}/export?format=md`;
    }
    window.ChatApp.onInfo();
  }
  function renderAll() { renderConvs(); renderHeader(); renderMessages(); updateSendBtn(); }

  function updateSendBtn() {
    const len = els.input.value.length;
    els.send.disabled = state.sending || !els.input.value.trim() || len > MAX_CHARS;
    els.counter.textContent = `${len} / ${MAX_CHARS}`;
    els.counter.className = len > MAX_CHARS ? 'over' : '';
  }
  function autoResize() { els.input.style.height = 'auto'; els.input.style.height = Math.min(els.input.scrollHeight, 170) + 'px'; }

  // ------------------------------------------------------------------ actions
  async function refreshConvs() {
    const data = await api('/conversations' + (state.search ? `?q=${encodeURIComponent(state.search)}` : ''));
    state.convs = data.conversations; renderConvs(); return data;
  }
  async function openConv(id) {
    try {
      const data = await api(`/conversations/${id}`);
      state.current = data.conversation; state.messages = data.messages; state.info = data.context; state.error = null;
      closeSidebar(); renderAll();
    } catch (e) { toast(e.message, 'error'); }
  }
  function newChat() {
    state.current = null; state.messages = []; state.info = null; state.error = null;
    closeSidebar(); renderAll(); els.input.focus();
  }
  async function renameConv(c) {
    const name = await promptName(c.title); if (!name) return;
    try {
      const data = await api(`/conversations/${c.id}`, { method: 'PATCH', body: { title: name } });
      if (state.current && state.current.id === c.id) state.current = data.conversation;
      await refreshConvs(); renderHeader(); toast('Conversation renamed', 'success');
    } catch (e) { toast(e.message, 'error'); }
  }
  async function deleteConv(c) {
    if (!(await confirmBox('Delete conversation?', `“${c.title}” and all its messages will be permanently deleted.`, 'Delete'))) return;
    try {
      await api(`/conversations/${c.id}`, { method: 'DELETE' });
      if (state.current && state.current.id === c.id) newChat();
      await refreshConvs(); toast('Conversation deleted', 'success');
    } catch (e) { toast(e.message, 'error'); }
  }
  async function clearConv() {
    if (!state.current) return;
    if (!(await confirmBox('Clear this chat?', 'All messages in this conversation will be removed. The conversation itself stays.', 'Clear chat'))) return;
    try {
      const data = await api(`/conversations/${state.current.id}/clear`, { method: 'POST' });
      state.messages = []; state.info = data.context; state.error = null;
      await refreshConvs(); renderAll(); toast('Chat cleared', 'success');
    } catch (e) { toast(e.message, 'error'); }
  }

  async function send(text) {
    text = (text || '').trim();
    if (!text || state.sending || text.length > MAX_CHARS) return;
    state.sending = true; state.error = null;
    try {
      if (!state.current) {
        const c = await api('/conversations', { method: 'POST', body: {} });
        state.current = c.conversation; state.messages = [];
      }
      state.messages.push({ role: 'user', content: text, created_at: new Date().toISOString(), _temp: true });
      els.input.value = ''; autoResize(); renderAll();
      const data = await api(`/conversations/${state.current.id}/messages`, { method: 'POST', body: { content: text } });
      state.messages = state.messages.filter((m) => !m._temp);
      state.messages.push(data.user_message, data.assistant_message);
      state.current = data.conversation; state.info = data.context;
    } catch (e) {
      state.messages = state.messages.filter((m) => !m._temp);
      els.input.value = text; autoResize(); state.error = e.message; toast(e.message, 'error');
    } finally {
      state.sending = false; await refreshConvs().catch(() => {}); renderAll();
    }
  }
  async function regenerate() {
    if (!state.current || state.sending) return;
    state.sending = true; state.error = null;
    const removed = state.messages.pop(); renderAll();
    try {
      const data = await api(`/conversations/${state.current.id}/regenerate`, { method: 'POST' });
      state.messages.push(data.assistant_message); state.info = data.context;
    } catch (e) { state.messages.push(removed); state.error = e.message; toast(e.message, 'error'); }
    finally { state.sending = false; renderAll(); }
  }
  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); toast('Copied to clipboard', 'success'); }
    catch {
      const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); toast('Copied to clipboard', 'success'); } catch { toast('Could not copy', 'error'); }
      ta.remove();
    }
  }

  // ------------------------------------------------------------------ sidebar
  const openSidebar = () => document.body.classList.add('sidebar-open');
  function closeSidebar() { document.body.classList.remove('sidebar-open'); }

  // ------------------------------------------------------------------- events
  $('#composer').addEventListener('submit', (e) => { e.preventDefault(); send(els.input.value); });
  els.input.addEventListener('input', () => { autoResize(); updateSendBtn(); });
  els.input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(els.input.value); }
  });
  $('#newChatBtn').onclick = newChat;
  $('#menuBtn').onclick = openSidebar;
  $('#overlay').onclick = closeSidebar;
  $('#clearBtn').onclick = clearConv;
  els.title.onclick = () => { if (state.current) renameConv(state.current); };
  $('#importBtn').onclick = () => $('#importFile').click();
  $('#importFile').addEventListener('change', async (e) => {
    const file = e.target.files[0]; e.target.value = ''; if (!file) return;
    const form = new FormData(); form.append('file', file);
    try {
      const r = await api('/import', { method: 'POST', form });
      await refreshConvs(); toast(`Imported ${r.imported} conversation(s)`, 'success');
      if (r.conversation_ids.length) openConv(r.conversation_ids[0]);
    } catch (err) { toast(err.message, 'error'); }
  });
  let searchTimer;
  els.search.addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(async () => { state.search = els.search.value.trim(); try { await refreshConvs(); } catch (e) { toast(e.message, 'error'); } }, 250);
  });
  document.addEventListener('click', (e) => { const m = $('#exportMenu'); if (m.open && !m.contains(e.target)) m.open = false; });
  document.addEventListener('keydown', (e) => {
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === 'k') { e.preventDefault(); openSidebar(); els.search.focus(); }
    else if (e.altKey && e.key.toLowerCase() === 'n') { e.preventDefault(); newChat(); }
    else if (mod && e.key === '/') { e.preventDefault(); window.ChatApp.focusSettings(); }
    else if (e.key === 'Escape') closeSidebar();
  });

  // Shared with settings.js
  window.ChatApp = {
    api, toast, state, onInfo: () => {}, focusSettings: () => {}, openSidebar,
  };

  // ------------------------------------------------------------------- start
  (async function init() {
    renderAll();
    try {
      const data = await refreshConvs();
      const last = state.convs.find((c) => c.id === data.last_conversation_id) || state.convs[0];
      if (last) await openConv(last.id);
    } catch (e) { toast(e.message, 'error'); }
  })();
})();
"""

SETTINGS_JS = r"""(() => {
  'use strict';
  const $ = (s) => document.querySelector(s);
  const { api, toast, state } = window.ChatApp;
  const PRESETS = [5, 10, 20, 30, 50];
  const card = $('#settingsCard'), toggle = $('#settingsToggle'), select = $('#limitSelect'), slider = $('#limitSlider');
  let limit = 20, maxTokens = 128000, saveTimer;
  const fmt = (n) => Number(n).toLocaleString('en-US');

  function render() {
    const info = state.info, has = !!(state.current && info);
    const total = has ? info.total_saved : 0;
    const used = Math.min(total, limit);
    select.value = PRESETS.includes(limit) ? String(limit) : 'custom';
    slider.value = limit;
    $('#limitLabel').textContent = `${limit} message${limit === 1 ? '' : 's'}`;
    $('#usageText').textContent = `${used} / ${limit} messages used`;
    $('#usageFill').style.width = (limit ? (used / limit) * 100 : 0) + '%';
    $('#tokenText').textContent = `Estimated prompt tokens: ${fmt(has ? info.est_tokens : 0)} / ${fmt(has ? info.max_tokens : maxTokens)}`;
    $('#statTotal').textContent = total;
    const note = $('#trimNote'), trimmed = total > limit;
    note.className = 'note ' + (trimmed ? 'warn' : 'ok');
    note.textContent = trimmed
      ? 'Older messages stay saved, but only the most recent ones are sent to the AI.'
      : 'All saved messages fit within the current context.';
  }

  async function refreshInfo() {
    if (!state.current) return render();
    try { state.info = (await api(`/conversations/${state.current.id}`)).context; } catch { /* ignore */ }
    render();
  }
  function saveLimit() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      try { await api('/settings', { method: 'PUT', body: { context_window_limit: limit } }); await refreshInfo(); }
      catch (e) { toast(e.message, 'error'); }
    }, 350);
  }
  function setLimit(v) { limit = Math.max(1, Math.min(100, parseInt(v, 10) || 1)); render(); saveLimit(); }

  select.addEventListener('change', () => { if (select.value === 'custom') { slider.focus(); } else setLimit(select.value); });
  slider.addEventListener('input', () => setLimit(slider.value));

  const model = $('#modelInput');
  model.addEventListener('change', async () => {
    try {
      const s = await api('/settings', { method: 'PUT', body: { preferred_model: model.value.trim() } });
      model.value = s.preferred_model; $('#modelPill').title = s.preferred_model; toast('Model updated', 'success');
    } catch (e) { toast(e.message, 'error'); }
  });

  function setOpen(open) {
    card.hidden = !open; toggle.setAttribute('aria-expanded', String(open));
    $('#toggleSign').textContent = open ? '−' : '+';
    try { localStorage.setItem('ctx_settings_open', open ? '1' : '0'); } catch { /* storage unavailable */ }
  }
  toggle.addEventListener('click', () => setOpen(card.hidden));
  try { if (localStorage.getItem('ctx_settings_open') === '0') setOpen(false); } catch { /* ignore */ }

  window.ChatApp.onInfo = render;
  window.ChatApp.focusSettings = () => { window.ChatApp.openSidebar(); setOpen(true); card.scrollIntoView({ block: 'nearest' }); select.focus(); };

  (async function init() {
    try {
      const s = await api('/settings');
      limit = s.context_window_limit; maxTokens = s.max_context_tokens;
      model.value = s.preferred_model; $('#modelPill').title = s.preferred_model;
      const status = $('#apiStatus');
      status.textContent = s.api_configured ? 'Groq API key detected.' : 'No valid Groq API key found. Add GROQ_API_KEY to your .env file and restart the server.';
      status.style.color = s.api_configured ? 'var(--ok)' : 'var(--err)';
      render();
    } catch (e) { toast(e.message, 'error'); }
  })();
})();
"""

ASSETS = {
    "style.css": (STYLE_CSS, "text/css"),
    "chat.js": (CHAT_JS, "application/javascript"),
    "settings.js": (SETTINGS_JS, "application/javascript"),
}


# ==========================================================================
# 9. APPLICATION FACTORY AND START-UP
# ==========================================================================
def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)
    logging.basicConfig(level=logging.INFO)

    init_db(app)
    app.teardown_appcontext(close_db)
    app.extensions["groq_service"] = app.config.get("GROQ_SERVICE") or GroqService(
        app.config["GROQ_API_KEY"], app.config["GROQ_MODEL"], max_tokens=app.config["MAX_RESPONSE_TOKENS"])

    for bp in (chat_bp, settings_bp, export_bp):
        app.register_blueprint(bp)

    @app.get("/")
    def index():
        return Response(INDEX_HTML, mimetype="text/html")

    @app.get("/assets/<name>")
    def assets(name):
        item = ASSETS.get(name)
        if item is None:
            abort(404)
        return Response(item[0], mimetype=item[1])

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.before_request
    def block_cross_site_writes():
        # Simple CSRF defence: our JavaScript always sends this custom header.
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.path.startswith("/api"):
            if request.headers.get("X-Requested-With") != "fetch":
                return jsonify(error="Forbidden request."), 403

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        return resp

    @app.errorhandler(ChatServiceError)
    def handle_service_error(err):
        return jsonify(error=err.message), err.status_code

    @app.errorhandler(HTTPException)
    def handle_http_error(err):
        if request.path.startswith("/api"):
            msg = err.description if (err.code or 500) < 500 else "Server error."
            return jsonify(error=msg), err.code
        return err

    @app.errorhandler(Exception)
    def handle_unexpected(err):
        app.logger.exception("Unhandled error: %s", type(err).__name__)
        return jsonify(error="Something went wrong on the server. Please try again."), 500

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)),
                    debug=os.getenv("FLASK_DEBUG") == "1")