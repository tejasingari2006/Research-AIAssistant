import os
import io
import sqlite3
import hashlib
import datetime
import streamlit as st
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from operator import add

# PDF extraction
try:
    from pypdf import PdfReader
    PDF_SUPPORT = True
except ImportError:
    try:
        from PyPDF2 import PdfReader
        PDF_SUPPORT = True
    except ImportError:
        PDF_SUPPORT = False

# ─────────────────────────────────────────────
# Database Layer (SQLite — no extra install)
# ─────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_papers.db")

def get_db():
    """Return a connection with row_factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Create tables if they don't exist."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS papers (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                filename    TEXT    NOT NULL,
                title       TEXT    NOT NULL,
                file_hash   TEXT    UNIQUE NOT NULL,
                content     TEXT    NOT NULL,
                word_count  INTEGER NOT NULL,
                uploaded_at TEXT    NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id    INTEGER NOT NULL,
                mode        TEXT    NOT NULL,
                result      TEXT    NOT NULL,
                created_at  TEXT    NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            )
        """)
        conn.commit()

def file_hash(content: str) -> str:
    return hashlib.md5(content.encode()).hexdigest()

def save_paper(filename: str, title: str, content: str) -> int:
    """Insert paper or return existing id if already stored."""
    fh = file_hash(content)
    with get_db() as conn:
        row = conn.execute("SELECT id FROM papers WHERE file_hash=?", (fh,)).fetchone()
        if row:
            return row["id"]
        cur = conn.execute(
            "INSERT INTO papers (filename, title, file_hash, content, word_count, uploaded_at) VALUES (?,?,?,?,?,?)",
            (filename, title, fh, content, len(content.split()),
             datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
        )
        conn.commit()
        return cur.lastrowid

def get_all_papers():
    with get_db() as conn:
        return conn.execute(
            "SELECT id, filename, title, word_count, uploaded_at FROM papers ORDER BY uploaded_at DESC"
        ).fetchall()

def get_paper_by_id(paper_id: int):
    with get_db() as conn:
        return conn.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()

def delete_paper(paper_id: int):
    with get_db() as conn:
        conn.execute("DELETE FROM papers WHERE id=?", (paper_id,))
        conn.commit()

def save_analysis(paper_id: int, mode: str, result: str):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO analyses (paper_id, mode, result, created_at) VALUES (?,?,?,?)",
            (paper_id, mode, result, datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
        )
        conn.commit()

def get_analyses_for_paper(paper_id: int):
    with get_db() as conn:
        return conn.execute(
            "SELECT mode, result, created_at FROM analyses WHERE paper_id=? ORDER BY created_at DESC",
            (paper_id,)
        ).fetchall()

# Initialise DB on every run (idempotent)
init_db()

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:          #080d14;
    --bg2:         #0f1823;
    --bg3:         #162030;
    --bg4:         #1c2b3f;
    --gold:        #f0b429;
    --gold-soft:   #f5c842;
    --gold-dim:    rgba(240,180,41,0.10);
    --gold-border: rgba(240,180,41,0.25);
    --teal:        #34d399;
    --teal-dim:    rgba(52,211,153,0.08);
    --teal-border: rgba(52,211,153,0.25);
    --rose:        #fb7185;
    --violet:      #a78bfa;
    --text:        #e2e8f0;
    --text2:       #94a3b8;
    --muted:       #4a5568;
    --border:      #1a2d40;
    --border2:     #243852;
    --radius:      12px;
    --radius-sm:   8px;
    --shadow:      0 4px 24px rgba(0,0,0,0.4);
    --shadow-sm:   0 2px 8px rgba(0,0,0,0.25);
}

/* ── Keyframes ───────────────────────────── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}
@keyframes pulse-ring {
    0%   { box-shadow: 0 0 0 0 rgba(240,180,41,0.35); }
    70%  { box-shadow: 0 0 0 8px rgba(240,180,41,0); }
    100% { box-shadow: 0 0 0 0 rgba(240,180,41,0); }
}
@keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
@keyframes spin {
    to { transform: rotate(360deg); }
}
@keyframes slideIn {
    from { opacity: 0; transform: translateX(-8px); }
    to   { opacity: 1; transform: translateX(0); }
}

/* ── Base ────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'DM Sans', system-ui, sans-serif !important;
    background: var(--bg) !important;
    color: var(--text) !important;
}
.stApp {
    background: var(--bg) !important;
}
.block-container {
    padding-top: 1.2rem !important;
    max-width: 980px !important;
    animation: fadeIn 0.4s ease;
}

/* ── Scrollbar ───────────────────────────── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }

/* ── Sidebar ─────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem !important;
}

/* ── Header ──────────────────────────────── */
.app-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.8rem 0 1.2rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.4rem;
    animation: fadeUp 0.5s ease;
}
.app-header-icon {
    width: 46px; height: 46px;
    background: linear-gradient(135deg, var(--gold-dim), rgba(240,180,41,0.05));
    border: 1px solid var(--gold-border);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; flex-shrink: 0;
    box-shadow: 0 0 20px rgba(240,180,41,0.1);
}
.app-header h1 {
    font-family: 'DM Serif Display', Georgia, serif !important;
    font-size: 1.7rem !important;
    font-weight: 400 !important;
    color: var(--text) !important;
    margin: 0 !important;
    line-height: 1.2;
    letter-spacing: -0.3px;
}
.app-header p {
    margin: 0.25rem 0 0 !important;
    font-size: 0.8rem !important;
    color: var(--text2) !important;
    font-weight: 300 !important;
    letter-spacing: 0.2px;
}

/* ── Stat cards row ──────────────────────── */
.stat-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 1.4rem;
    animation: fadeUp 0.5s ease 0.1s both;
}
.stat-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.85rem 1rem;
    transition: border-color 0.2s, transform 0.2s, box-shadow 0.2s;
}
.stat-card:hover {
    border-color: var(--gold-border);
    transform: translateY(-1px);
    box-shadow: var(--shadow-sm);
}
.stat-card-value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: var(--gold-soft);
    line-height: 1;
    margin-bottom: 0.2rem;
}
.stat-card-label {
    font-size: 0.73rem;
    color: var(--text2);
    font-weight: 400;
}

/* ── Tabs ────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg2) !important;
    border-radius: var(--radius) !important;
    padding: 4px !important;
    gap: 2px !important;
    border: 1px solid var(--border) !important;
    animation: fadeIn 0.4s ease 0.15s both;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text2) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.2rem !important;
    border: none !important;
    transition: color 0.18s, background 0.18s !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--text) !important;
    background: var(--bg3) !important;
}
.stTabs [aria-selected="true"] {
    background: var(--bg4) !important;
    color: var(--gold) !important;
    box-shadow: 0 1px 8px rgba(0,0,0,0.4), 0 0 0 1px rgba(240,180,41,0.1) !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.stTabs [data-baseweb="tab-border"]    { display: none !important; }

/* ── Inputs ──────────────────────────────── */
.stTextInput input, .stTextArea textarea {
    background: var(--bg2) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.7rem 1rem !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px rgba(240,180,41,0.1) !important;
    outline: none !important;
}
.stTextInput > label, .stTextArea > label, .stSelectbox > label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.7rem !important;
    color: var(--muted) !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    margin-bottom: 6px !important;
}

/* ── Selectbox ───────────────────────────── */
.stSelectbox [data-baseweb="select"] > div:first-child {
    background: var(--bg2) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    transition: border-color 0.2s !important;
}
.stSelectbox [data-baseweb="select"] > div:first-child:focus-within {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px rgba(240,180,41,0.1) !important;
}

/* ── Radio ───────────────────────────────── */
.stRadio > div { gap: 0.5rem !important; }
.stRadio label {
    background: var(--bg2) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.45rem 1.1rem !important;
    color: var(--text2) !important;
    font-size: 0.85rem !important;
    cursor: pointer !important;
    transition: all 0.18s !important;
}
.stRadio label:hover {
    border-color: var(--border2) !important;
    color: var(--text) !important;
}
.stRadio label:has(input:checked) {
    border-color: var(--gold-border) !important;
    background: var(--gold-dim) !important;
    color: var(--gold) !important;
    box-shadow: 0 0 0 1px var(--gold-border) !important;
}

/* ── Buttons ─────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #f0b429 0%, #c98f0a 100%) !important;
    color: #08100a !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.2px !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 0.6rem 1.5rem !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
    box-shadow: 0 2px 10px rgba(240,180,41,0.3) !important;
    position: relative !important;
    overflow: hidden !important;
}
.stButton > button::after {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(rgba(255,255,255,0.1), transparent);
    pointer-events: none;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 22px rgba(240,180,41,0.45) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
    box-shadow: 0 2px 8px rgba(240,180,41,0.2) !important;
}

/* ── File uploader ───────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--bg2) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.2s, background 0.2s !important;
    padding: 0.5rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--gold-border) !important;
    background: var(--gold-dim) !important;
}

/* ── Expander ────────────────────────────── */
details {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    overflow: hidden !important;
    transition: border-color 0.2s !important;
    margin-bottom: 6px !important;
}
details:hover { border-color: var(--border2) !important; }
details[open] { border-color: var(--border2) !important; }
details summary {
    padding: 0.8rem 1.1rem !important;
    font-size: 0.88rem !important;
    color: var(--text) !important;
    cursor: pointer !important;
    transition: background 0.15s !important;
    user-select: none;
}
details summary:hover { background: var(--bg3) !important; }

/* ── Alerts ──────────────────────────────── */
.stAlert {
    border-radius: var(--radius) !important;
    font-size: 0.87rem !important;
    border: 1px solid transparent !important;
    animation: fadeUp 0.3s ease !important;
}

/* ── Spinner ─────────────────────────────── */
.stSpinner > div { border-top-color: var(--gold) !important; }

/* ── Divider ─────────────────────────────── */
hr { border-color: var(--border) !important; margin: 1.2rem 0 !important; }

/* ══════════════════════════════════════════
   CUSTOM COMPONENTS
══════════════════════════════════════════ */

/* Metric pill row */
.metric-row {
    display: flex;
    gap: 7px;
    margin: 0.9rem 0;
    flex-wrap: wrap;
    animation: fadeIn 0.4s ease;
}
.metric-chip {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 4px 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text2);
    white-space: nowrap;
    transition: border-color 0.15s;
}
.metric-chip:hover { border-color: var(--border2); }
.metric-chip span  { color: var(--teal); font-weight: 600; }
.metric-chip.gold  { border-color: var(--gold-border); color: var(--gold); background: var(--gold-dim); }
.metric-chip.teal  { border-color: var(--teal-border); color: var(--teal); background: var(--teal-dim); }

/* Mode badges */
.mode-badge {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 11px;
    border-radius: 20px;
    font-size: 0.73rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 500;
    letter-spacing: 0.4px;
}
.badge-summarize { background: var(--gold-dim);  color: var(--gold);   border: 1px solid var(--gold-border); }
.badge-findings  { background: var(--teal-dim);  color: var(--teal);   border: 1px solid var(--teal-border); }
.badge-review    { background: rgba(251,113,133,0.08); color: var(--rose);   border: 1px solid rgba(251,113,133,0.22); }
.badge-suggest   { background: rgba(167,139,250,0.08); color: var(--violet); border: 1px solid rgba(167,139,250,0.22); }

/* Result card — fade up when it appears */
.result-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--gold);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    margin-top: 0.9rem;
    line-height: 1.85;
    font-size: 0.93rem;
    animation: fadeUp 0.5s ease;
    box-shadow: var(--shadow-sm);
}

/* Chat bubbles */
.chat-wrap {
    animation: fadeUp 0.35s ease;
}
.chat-user {
    display: flex; justify-content: flex-end;
    margin-bottom: 0.9rem;
}
.chat-user-inner {
    display: flex; flex-direction: column; align-items: flex-end; gap: 3px;
}
.chat-user-bubble {
    background: var(--bg4);
    border: 1px solid var(--border2);
    border-radius: 16px 16px 3px 16px;
    padding: 0.75rem 1.1rem;
    max-width: 76%;
    font-size: 0.93rem;
    line-height: 1.65;
    color: var(--text);
    box-shadow: var(--shadow-sm);
}
.chat-ts {
    font-size: 0.68rem;
    color: var(--muted);
    font-family: 'JetBrains Mono', monospace;
    padding: 0 4px;
}
.chat-bot {
    display: flex; justify-content: flex-start; align-items: flex-start;
    gap: 0.65rem;
    margin-bottom: 0.9rem;
}
.chat-bot-avatar {
    width: 32px; height: 32px; flex-shrink: 0;
    background: linear-gradient(135deg, var(--gold-dim), rgba(240,180,41,0.04));
    border: 1px solid var(--gold-border);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem;
    margin-top: 3px;
    flex-shrink: 0;
}
.chat-bot-inner {
    display: flex; flex-direction: column; gap: 3px; max-width: 82%;
}
.chat-bot-bubble {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 3px 16px 16px 16px;
    padding: 0.8rem 1.1rem;
    font-size: 0.93rem;
    line-height: 1.78;
    color: var(--text);
    box-shadow: var(--shadow-sm);
}

/* Suggestion chips */
.suggestion-row {
    display: flex; gap: 8px; flex-wrap: wrap;
    margin: 1rem 0 0.5rem;
    animation: slideIn 0.4s ease;
}
.suggestion-chip {
    background: var(--bg3);
    border: 1px solid var(--border2);
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 0.8rem;
    color: var(--text2);
    cursor: pointer;
    transition: all 0.15s;
    white-space: nowrap;
}
.suggestion-chip:hover {
    border-color: var(--gold-border);
    color: var(--gold);
    background: var(--gold-dim);
}

/* Banners */
.banner {
    border-radius: var(--radius);
    padding: 0.7rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.83rem;
    font-family: 'DM Sans', sans-serif;
    display: flex; align-items: center; gap: 0.6rem;
    animation: fadeIn 0.3s ease;
}
.banner-teal  { background: var(--teal-dim); border: 1px solid var(--teal-border); color: var(--teal);  }
.banner-gold  { background: var(--gold-dim); border: 1px solid var(--gold-border); color: var(--gold);  }
.banner-muted { background: var(--bg3);      border: 1px solid var(--border);      color: var(--text2); }

/* Sub-label */
.sub-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.1px;
    margin-bottom: 0.5rem;
    display: block;
}

/* Sidebar agent card */
.agent-card {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.6rem 0.85rem;
    margin-bottom: 0.4rem;
    display: flex; align-items: center; gap: 0.65rem;
    transition: border-color 0.15s, transform 0.15s;
    cursor: default;
}
.agent-card:hover {
    border-color: var(--border2);
    transform: translateX(2px);
}
.agent-card-icon { font-size: 1rem; flex-shrink: 0; }
.agent-card-name { font-size: 0.82rem; font-weight: 500; color: var(--text); }
.agent-card-desc { font-size: 0.72rem; color: var(--muted); margin-top: 1px; }

/* Sidebar stat chips */
.sb-stat {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.55rem 0.9rem;
    margin-bottom: 0.4rem;
    display: flex; justify-content: space-between; align-items: center;
}
.sb-stat-label { font-size: 0.77rem; color: var(--text2); }
.sb-stat-value { font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; color: var(--gold); font-weight: 500; }

/* Mode description box */
.mode-desc {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.65rem 0.9rem;
    font-size: 0.83rem;
    color: var(--text2);
    margin-bottom: 1rem;
    display: flex; align-items: flex-start; gap: 0.5rem;
    animation: fadeIn 0.25s ease;
}

/* Preview code block */
.preview-block {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.9rem 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--text2);
    max-height: 220px;
    overflow-y: auto;
    white-space: pre-wrap;
    line-height: 1.6;
}

/* Paper card in library */
.paper-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s, box-shadow 0.2s, transform 0.2s;
    animation: fadeUp 0.35s ease;
}
.paper-card:hover {
    border-color: var(--gold-border);
    box-shadow: 0 4px 20px rgba(240,180,41,0.07);
    transform: translateY(-1px);
}
.paper-card-title {
    font-family: 'DM Serif Display', serif;
    font-size: 0.98rem;
    color: var(--text);
    margin-bottom: 0.35rem;
    line-height: 1.3;
}
.paper-card-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--muted);
    display: flex; gap: 14px; flex-wrap: wrap; margin-top: 0.2rem;
}
.paper-card-meta span { display: flex; align-items: center; gap: 4px; }

/* Empty state */
.empty-state {
    text-align: center;
    padding: 3rem 2rem;
    background: var(--bg2);
    border: 2px dashed var(--border);
    border-radius: var(--radius);
    color: var(--text2);
    animation: fadeIn 0.4s ease;
}
.empty-state-icon { font-size: 2.5rem; margin-bottom: 0.8rem; display: block; }
.empty-state-title { font-family: 'DM Serif Display', serif; font-size: 1.1rem; color: var(--text); margin-bottom: 0.4rem; }
.empty-state-desc  { font-size: 0.83rem; color: var(--text2); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# API Key & Model Init
# ─────────────────────────────────────────────
api_key = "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"

if not api_key:
    st.error("GROQ_API_KEY not set. Please configure it.")
    st.stop()

summarizer_model = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.2, api_key=api_key)
extractor_model  = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.1, api_key=api_key)
review_model     = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.3, api_key=api_key)
suggest_model    = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.4, api_key=api_key)
planner_model    = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.0, api_key=api_key)

# ─────────────────────────────────────────────
# State
# ─────────────────────────────────────────────
class ResearchState(TypedDict):
    query: str
    mode: str
    messages: Annotated[list, add]
    response: str

# ─────────────────────────────────────────────
# Tools
# ─────────────────────────────────────────────
@tool
def paper_summarizer_tool(paper_text: str) -> str:
    """Summarize a research paper into a detailed, structured overview."""
    prompt = f"""You are a senior academic researcher and science communicator with expertise across all fields.
Your task is to produce a thorough, publication-quality summary of the research paper provided.

PAPER CONTENT:
{paper_text}

Produce a DETAILED structured summary using exactly the following sections:

---

### 1. 📌 Title, Authors & Publication Context
- Full title (if available), author names, affiliations, publication year, venue/journal.
- If not explicitly stated, infer what you can from the text.

### 2. 🎯 Research Problem & Motivation
- What specific problem or gap in knowledge does this paper address?
- Why is this problem important? What are the real-world or theoretical consequences of not solving it?
- What limitations of prior work motivated this research?

### 3. 🔬 Objectives & Research Questions
- State the primary objectives clearly.
- List the specific research questions or hypotheses being tested.

### 4. ⚙️ Methodology & Approach
- Describe the research design in detail (experimental, survey, simulation, theoretical, etc.).
- What datasets, tools, frameworks, or instruments were used?
- What is the pipeline or workflow the authors follow?
- Any novel technical contributions to methodology itself?

### 5. 📊 Results & Key Findings
- Enumerate the main results with specific numbers, metrics, or statistics where available.
- Distinguish between primary results and secondary/supporting findings.
- Were the results consistent with the hypotheses?

### 6. 💡 Contributions & Novelty
- What does this paper contribute that did not exist before?
- How does it advance the state of the art?
- Is the contribution theoretical, empirical, methodological, or applied?

### 7. 🌍 Implications & Applications
- What are the practical applications of these findings?
- Which industries, domains, or communities benefit most?
- What policy, design, or engineering decisions could be informed by this work?

### 8. ⚠️ Limitations & Threats to Validity
- What are the acknowledged or unacknowledged limitations?
- Scope constraints, dataset biases, generalizability concerns, reproducibility issues?

### 9. 🔭 Future Work
- What future directions do the authors suggest?
- What open questions remain unanswered?

---

Write each section with depth — minimum 3–5 sentences per section. Be analytical, not just descriptive.
Use precise academic language. Where numbers or metrics are available, always include them.
"""
    return summarizer_model.invoke(prompt).content


@tool
def key_findings_extractor_tool(paper_text: str) -> str:
    """Extract and deeply analyse key findings, contributions, and insights from a research paper."""
    prompt = f"""You are an expert research analyst with deep domain knowledge across science, engineering, and social sciences.
Your task is to perform a rigorous, comprehensive extraction and analysis of key findings from the paper below.

PAPER CONTENT:
{paper_text}

Produce a DETAILED extraction report using exactly the following structure:

---

### 1. 🏆 Primary Contributions (ranked by significance)
For each contribution:
- **What**: State the contribution precisely.
- **Why it matters**: Explain the scientific or practical significance.
- **How it advances prior work**: Contrast with what was known before.

### 2. 🔑 Key Findings (exhaustive bullet list)
List every significant finding. For each:
- State the finding clearly and specifically.
- Include exact numbers, percentages, p-values, accuracy scores, or effect sizes wherever present.
- Note whether the finding is expected, surprising, or contradicts existing literature.

### 3. 🧪 Technical & Methodological Innovations
- What new methods, architectures, algorithms, or frameworks are introduced?
- How do they differ from existing approaches?
- What are their computational or practical advantages?

### 4. 📈 Quantitative Results & Benchmarks
- List all reported metrics (accuracy, F1, BLEU, RMSE, etc.) with their values.
- Compare against baselines if reported.
- Note dataset sizes, experimental conditions, and reproducibility details.

### 5. 🌟 Novelty Analysis
- What is genuinely new in this work vs. incremental improvement?
- Does this paper open a new research direction or close an existing one?
- Rate novelty: Incremental / Moderate / High / Paradigm-shifting — and justify.

### 6. 🔗 Connections to Existing Literature
- Which prior works does this paper build on, challenge, or extend?
- Name specific seminal papers or authors in the field if referenced.
- Where does this fit in the broader research landscape?

### 7. 💼 Practical & Industrial Applications
- Specific use cases where these findings can be directly applied.
- Which industries or sectors would benefit most and how?
- Any deployment considerations, risks, or prerequisites?

### 8. ❓ Unresolved Questions & Research Gaps Exposed
- What questions does this paper raise but not answer?
- What gaps does it expose in the field?
- What follow-up experiments or studies are needed?

---

Be exhaustive. If data is available, always cite it. Do not omit findings even if they seem minor.
"""
    return extractor_model.invoke(prompt).content


@tool
def literature_review_tool(research_topic: str) -> str:
    """Generate a comprehensive, scholarly literature review for a given research topic."""
    prompt = f"""You are a distinguished academic with 20+ years of experience writing systematic literature reviews for top-tier journals.
Your task is to write a comprehensive, deeply analytical literature review on the topic below.

TOPIC: {research_topic}

Write a FULL scholarly literature review with the following sections. Each section must be substantive — minimum 4–6 sentences, with depth and specificity:

---

### 1. 📖 Introduction & Scope
- Define the topic and its boundaries.
- Explain why this topic is significant in the current academic and practical landscape.
- State what this review covers and what it intentionally excludes.
- Mention the time period and types of sources considered.

### 2. 🏛️ Theoretical Foundations & Conceptual Framework
- What are the foundational theories, models, or frameworks underpinning this field?
- Who are the key theorists and what did they establish?
- Define essential terminology and constructs used across the literature.
- How have theoretical perspectives shifted over time?

### 3. 📅 Historical Evolution & Milestones
- Trace the development of this field chronologically.
- Identify landmark papers, discoveries, or technological breakthroughs.
- What triggered major paradigm shifts in this area?
- How has the field matured from early work to current state?

### 4. 🔥 Major Research Themes & Active Debates
- Identify 4–6 dominant research themes currently active in this area.
- For each theme: describe the core question, leading approaches, and key findings.
- Where do researchers disagree? What are the active controversies or competing schools of thought?

### 5. ⚙️ Methodological Landscape
- What research methodologies dominate this field (quantitative, qualitative, mixed, experimental, computational)?
- What datasets, benchmarks, or experimental setups are most commonly used?
- What are the methodological strengths and weaknesses prevalent in this literature?
- Are there emerging methodological trends (e.g., deep learning, large-scale surveys, meta-analyses)?

### 6. 📊 Key Empirical Findings Across the Literature
- Synthesise what the collective body of research has established as fact.
- Where is there strong consensus? Where is evidence mixed or contradictory?
- Highlight meta-analyses or systematic reviews that aggregate findings.

### 7. 🚧 Gaps, Limitations & Underexplored Areas
- What questions remain unanswered despite significant research effort?
- Which populations, contexts, or scenarios are understudied?
- What methodological weaknesses pervade the existing literature?
- Where is there a lack of replication or longitudinal data?

### 8. 🌐 Interdisciplinary Connections
- What other fields intersect with or inform this topic?
- What can this field learn from adjacent disciplines?
- Are there productive cross-disciplinary collaborations worth highlighting?

### 9. 🔭 Future Research Directions
- What are the most promising and needed research directions?
- What technological, social, or scientific developments will shape this field?
- Propose 4–5 specific, concrete research questions the field should prioritise.

### 10. ✅ Synthesis & Conclusion
- Summarise the state of the field in 2–3 paragraphs.
- What is the overall trajectory of this research area?
- What is the most important takeaway for a new researcher entering this field?

---

Write in formal academic prose throughout. Be specific — cite trends, name influential research clusters or groups where known,
and use precise language. Avoid vague generalities.
"""
    return review_model.invoke(prompt).content


@tool
def research_suggestion_tool(context: str) -> str:
    """Provide deep, context-aware research suggestions, directions, and a concrete research roadmap."""
    prompt = f"""You are a world-class research mentor and academic strategist who has guided hundreds of PhD students and faculty.
Your task is to provide deeply personalised, actionable, and strategic research guidance based on the context below.

RESEARCH CONTEXT:
{context}

Produce a COMPREHENSIVE research guidance report with the following sections:

---

### 1. 🗺️ Research Landscape Overview
- Where does this research sit within the broader academic landscape?
- What is the current state of knowledge in this area?
- Is this a mature field, an emerging area, or a niche domain? What are the implications of that?

### 2. 🔬 Specific Research Questions Worth Pursuing (minimum 6)
For each question:
- State the question precisely.
- Explain why it is important and what gap it fills.
- Suggest a feasible methodological approach to answer it.
- Estimate difficulty: Accessible / Moderate / Challenging.

### 3. 📚 Related Research Areas to Explore (minimum 6)
For each area:
- Name the area and explain its relevance.
- Identify 2–3 key papers or researchers associated with it.
- Describe how engaging with this area would strengthen the research.

### 4. ⚙️ Methodological Recommendations
- What research designs are best suited to this topic?
- What datasets, tools, or experimental setups should be considered?
- What statistical or analytical methods are most appropriate?
- Are there any methodological pitfalls to avoid that are common in this area?

### 5. 📰 Key Journals, Conferences & Publication Venues
- List 5–8 top venues (journals and conferences) where this research is published.
- For each: mention focus area, impact, and submission considerations.
- Which venues are most competitive? Which are more accessible for early-stage work?

### 6. 🤝 Collaboration & Interdisciplinary Opportunities
- Which adjacent fields or disciplines should this researcher engage with?
- What types of collaborators (industry, other academia, government) would strengthen the work?
- Are there specific research groups, labs, or centres known for this area?

### 7. 🛠️ Tools, Resources & Infrastructure
- What software, frameworks, libraries, or platforms are essential?
- What datasets or corpora should the researcher familiarise themselves with?
- Are there any open-source projects or communities worth contributing to?

### 8. ⚠️ Challenges & Risk Mitigation
- What are the main risks or obstacles in this research direction?
- What common mistakes do researchers in this area make?
- How can the researcher de-risk their work early?

### 9. 🗓️ Concrete Research Roadmap (12-month plan)
- **Months 1–2**: Foundation (literature, tools, preliminary experiments)
- **Months 3–4**: Problem formulation and pilot study
- **Months 5–7**: Core experimental work
- **Months 8–9**: Analysis and writing
- **Months 10–12**: Submission, revision, and dissemination
- For each phase: specific deliverables and milestones.

### 10. 💎 Strategic Advice
- What would distinguish excellent from average work in this area?
- What is the single most impactful thing this researcher could do in the next 30 days?
- What long-term habits or practices will make them successful in this research direction?

---

Be specific, practical, and encouraging. Avoid generic advice. Every suggestion should be directly relevant to the context provided.
"""
    return suggest_model.invoke(prompt).content


@tool
def citation_formatter_tool(paper_info: str) -> str:
    """Extract paper metadata and format into all major citation styles with detailed bibliographic notes."""
    prompt = f"""You are an expert academic librarian and citation specialist with mastery of all major citation styles.
Your task is to extract all available bibliographic information from the text and produce properly formatted citations.

PAPER CONTENT / INFO:
{paper_info}

Produce the following output:

---

### 📋 Extracted Bibliographic Information
First, extract and list all available metadata:
- **Title**: (extract from text)
- **Authors**: (list all authors found)
- **Year**: (publication year)
- **Journal/Conference/Publisher**: 
- **Volume / Issue / Pages**: (if available)
- **DOI / URL**: (if available)
- **Institution/Affiliation**: (if mentioned)

Note: Mark any field as [Not found in text] if unavailable.

---

### 📎 Formatted Citations

**APA 7th Edition:**
[Full APA citation here]

**MLA 9th Edition:**
[Full MLA citation here]

**Chicago Author-Date:**
[Full Chicago citation here]

**IEEE:**
[Full IEEE citation here]

**Harvard:**
[Full Harvard citation here]

**Vancouver (Medical/Biomedical):**
[Full Vancouver citation here]

---

### 📝 In-text Citation Examples

**APA**: (Author, Year)
**MLA**: (Author Page)
**Chicago**: (Author Year, Page)
**IEEE**: [Reference number]

---

### 💡 Citation Notes
- Flag any unusual formatting considerations (e.g., many authors, no DOI, preprint vs published).
- If the paper appears to be a conference paper vs journal article, note the difference in formatting.
- Provide a BibTeX entry for LaTeX users:

```bibtex
@article{{key,
  title  = {{}},
  author = {{}},
  year   = {{}},
  journal= {{}},
  volume = {{}},
  pages  = {{}}
}}
```

---

If critical information is missing, provide the citation with [Unknown] placeholders and explain what additional
information would be needed to complete it.
"""
    return extractor_model.invoke(prompt).content


tools = [
    paper_summarizer_tool,
    key_findings_extractor_tool,
    literature_review_tool,
    research_suggestion_tool,
    citation_formatter_tool,
]

# ─────────────────────────────────────────────
# Mode → Prompt Templates
# ─────────────────────────────────────────────
MODE_PROMPTS = {
    "📄 Summarize Paper": """
You are an AI research assistant. Follow these steps exactly:
1. Use paper_summarizer_tool to summarize the paper/abstract.
2. Use key_findings_extractor_tool to extract key findings.
3. Use citation_formatter_tool to format a citation if paper details are available.

Provide a clean, structured final output combining all three.

Input:
{query}
""",

    "🔍 Extract Key Findings": """
You are an AI research analyst. Follow these steps:
1. Use key_findings_extractor_tool to extract all key findings, contributions, and metrics.
2. Use research_suggestion_tool to suggest related research areas and questions based on these findings.

Provide a comprehensive extraction with actionable suggestions.

Input:
{query}
""",

    "📚 Generate Literature Review": """
You are an AI academic writing assistant. Follow these steps:
1. Use literature_review_tool to generate a full structured literature review.
2. Use research_suggestion_tool to identify research gaps and next steps.

Write a thorough, scholarly literature review followed by research recommendations.

Topic:
{query}
""",

    "💡 Research Suggestions": """
You are an AI research advisor. Follow these steps:
1. Use research_suggestion_tool to provide context-aware suggestions, questions, and next steps.
2. Use literature_review_tool to briefly outline the theoretical background of this area.

Give concrete, actionable research guidance.

Context:
{query}
""",

    "🔄 Full Pipeline": """
You are a comprehensive AI research assistant. Execute the full research pipeline:
1. Use paper_summarizer_tool to summarize.
2. Use key_findings_extractor_tool to extract findings and contributions.
3. Use literature_review_tool to generate a literature review for the topic area.
4. Use research_suggestion_tool to provide suggestions and next steps.
5. Use citation_formatter_tool to generate citation formats.

Deliver a complete, publication-ready research summary package.

Input:
{query}
"""
}

# ─────────────────────────────────────────────
# LangGraph Node
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# LangGraph Node — deterministic direct calls
# (avoids tool_use_failed from weak 8b model)
# ─────────────────────────────────────────────
def research_agent_node(state: ResearchState) -> ResearchState:
    query = state["query"]
    mode  = state["mode"]
    parts = []

    if mode == "📄 Summarize Paper":
        parts.append("## 📄 Summary\n" + paper_summarizer_tool.invoke({"paper_text": query}))
        parts.append("## 🔍 Key Findings\n" + key_findings_extractor_tool.invoke({"paper_text": query}))
        parts.append("## 📖 Citation\n" + citation_formatter_tool.invoke({"paper_info": query}))

    elif mode == "🔍 Extract Key Findings":
        parts.append("## 🔍 Key Findings & Contributions\n" + key_findings_extractor_tool.invoke({"paper_text": query}))
        parts.append("## 💡 Related Research Suggestions\n" + research_suggestion_tool.invoke({"context": query}))

    elif mode == "📚 Generate Literature Review":
        parts.append("## 📚 Literature Review\n" + literature_review_tool.invoke({"research_topic": query}))
        parts.append("## 💡 Research Gaps & Next Steps\n" + research_suggestion_tool.invoke({"context": query}))

    elif mode == "💡 Research Suggestions":
        parts.append("## 💡 Research Suggestions\n" + research_suggestion_tool.invoke({"context": query}))
        parts.append("## 📚 Theoretical Background\n" + literature_review_tool.invoke({"research_topic": query}))

    elif mode == "🔄 Full Pipeline":
        parts.append("## 📄 Summary\n"               + paper_summarizer_tool.invoke({"paper_text": query}))
        parts.append("## 🔍 Key Findings\n"          + key_findings_extractor_tool.invoke({"paper_text": query}))
        parts.append("## 📚 Literature Review\n"     + literature_review_tool.invoke({"research_topic": query}))
        parts.append("## 💡 Research Suggestions\n"  + research_suggestion_tool.invoke({"context": query}))
        parts.append("## 📖 Citations\n"             + citation_formatter_tool.invoke({"paper_info": query}))

    else:
        parts.append(query)

    text = "\n\n---\n\n".join(parts)
    return {
        **state,
        "response": text,
        "messages": state["messages"] + [AIMessage(content=text)],
    }

def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("research_agent", research_agent_node)
    graph.add_edge(START, "research_agent")
    graph.add_edge("research_agent", END)
    return graph.compile()

workflow = build_graph()

# ─────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "qa_messages" not in st.session_state:
    st.session_state.qa_messages = []
if "qa_prefill" not in st.session_state:
    st.session_state.qa_prefill = ""
if "qa_pending" not in st.session_state:
    st.session_state.qa_pending = None

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:0.6rem 0 1rem;'>
        <div style='display:flex;align-items:center;gap:0.6rem;margin-bottom:0.3rem;'>
            <div style='width:32px;height:32px;background:var(--gold-dim);border:1px solid var(--gold-border);
                        border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:1rem;'>🔬</div>
            <div>
                <p style='font-family:DM Serif Display,serif;font-size:1rem;color:var(--text);margin:0;'>Research Assistant</p>
                <p style='font-size:0.7rem;color:var(--muted);margin:0;'>LangGraph · Groq · SQLite</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Stats
    all_papers   = get_all_papers()
    db_count     = len(all_papers)
    session_q    = len(st.session_state.history)
    total_words  = sum(p["word_count"] for p in all_papers)

    st.markdown(f"""
    <div class='sb-stat'><span class='sb-stat-label'>📚 Papers saved</span><span class='sb-stat-value'>{db_count}</span></div>
    <div class='sb-stat'><span class='sb-stat-label'>🔍 Total words</span><span class='sb-stat-value'>{total_words:,}</span></div>
    <div class='sb-stat'><span class='sb-stat-label'>⚡ Session analyses</span><span class='sb-stat-value'>{session_q}</span></div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<span class='sub-label'>AI Agents</span>", unsafe_allow_html=True)

    agents_info = [
        ("📄", "Paper Summarizer",    "Structured abstracts & overviews"),
        ("🔍", "Findings Extractor",  "Key results & contributions"),
        ("📚", "Literature Reviewer", "Full academic literature survey"),
        ("💡", "Research Advisor",    "Questions, gaps & next steps"),
        ("📖", "Citation Formatter",  "APA · MLA · Chicago · IEEE"),
    ]
    for icon, name, desc in agents_info:
        st.markdown(f"""
        <div class='agent-card'>
            <div class='agent-card-icon'>{icon}</div>
            <div>
                <div class='agent-card-name'>{name}</div>
                <div class='agent-card-desc'>{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem;color:var(--muted);line-height:1.7;'>
        <b style='color:var(--text2);'>💬 Ask Questions</b> — query all papers at once<br>
        <b style='color:var(--text2);'>🔬 Analyze</b> — run AI agents on a paper<br>
        <b style='color:var(--text2);'>🗄 Library</b> — manage your paper collection
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────
st.markdown("""
<div class='app-header'>
    <div class='app-header-icon'>🔬</div>
    <div>
        <h1>Research Assistant</h1>
        <p>AI-powered · Summarize · Extract · Ask questions across your paper library</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Tabs  —  Q&A is first / home tab
# ─────────────────────────────────────────────
tab_qa, tab_analyze, tab_library = st.tabs(["💬 Ask Questions", "🔬 Analyze", "🗄 Library"])

# ═══════════════════════════════════════════════
# TAB 2 — ANALYZE
# ═══════════════════════════════════════════════
with tab_analyze:

    # Mode selector
    col_mode, col_spacer = st.columns([2, 3])
    with col_mode:
        selected_mode = st.selectbox(
            "ANALYSIS MODE",
            list(MODE_PROMPTS.keys()),
            index=0
        )

    # Mode description
    mode_descriptions = {
        "📄 Summarize Paper": ("📄", "Upload a PDF or TXT paper. Get a structured summary + key findings + citation."),
        "🔍 Extract Key Findings": ("🔍", "Upload a paper to extract contributions, metrics, and novel insights + suggestions."),
        "📚 Generate Literature Review": ("📚", "Enter a research topic to generate a full structured literature review."),
        "💡 Research Suggestions": ("💡", "Describe your research context to get tailored questions, gaps, and next steps."),
        "🔄 Full Pipeline": ("🔄", "Upload a paper to run all 5 agents — summary, findings, review, suggestions, citations."),
    }
    icon_d, desc_d = mode_descriptions[selected_mode]
    st.markdown(f"""
    <div class='mode-desc'>
        <span style='font-size:1rem;flex-shrink:0;'>{icon_d}</span>
        <span>{desc_d}</span>
    </div>
    """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────
    # Helper: extract text from uploaded file
    # ─────────────────────────────────────────────
    def extract_text_from_file(uploaded_file) -> str:
        name = uploaded_file.name.lower()
        if name.endswith(".txt"):
            return uploaded_file.read().decode("utf-8", errors="ignore")
        if name.endswith(".pdf"):
            if not PDF_SUPPORT:
                st.error("pypdf is not installed. Run: pip install pypdf")
                return ""
            reader = PdfReader(io.BytesIO(uploaded_file.read()))
            text_parts = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            return "\n\n".join(text_parts)
        return ""

    # ─────────────────────────────────────────────
    # Token-safe truncation
    # ─────────────────────────────────────────────
    MAX_WORDS = 3000

    def truncate_for_llm(text: str, max_words: int = MAX_WORDS):
        words = text.split()
        if len(words) <= max_words:
            return text, False
        head_words = int(max_words * 0.80)
        tail_words = max_words - head_words
        head = " ".join(words[:head_words])
        tail = " ".join(words[-tail_words:])
        truncated = (
            head
            + "\n\n[... middle sections omitted to fit token limit ...]\n\n"
            + tail
        )
        return truncated, True

    # ─────────────────────────────────────────────
    # Input: file upload OR text box
    # ─────────────────────────────────────────────
    PAPER_MODES = {"📄 Summarize Paper", "🔍 Extract Key Findings", "🔄 Full Pipeline"}

    user_input = ""
    extracted_filename = ""
    current_paper_id   = None

    if selected_mode in PAPER_MODES:
        st.markdown("""
        <p style='font-family: JetBrains Mono, monospace; font-size: 0.8rem;
                  color: #8b949e; text-transform: uppercase; letter-spacing: 0.8px;
                  margin-bottom: 0.3rem;'>PAPER SOURCE</p>
        """, unsafe_allow_html=True)

        # ── Source toggle ────────────────────────────
        saved_papers = get_all_papers()
        source_options = ["⬆ Upload new paper"]
        if saved_papers:
            source_options.append("📚 Use paper from library")

        paper_source = st.radio(
            "source", source_options, horizontal=True, label_visibility="collapsed"
        )

        # ── Branch: Use from library ─────────────────
        if paper_source == "📚 Use paper from library":
            lib_map = {f"{p['title']}  ({p['uploaded_at']})": p["id"] for p in saved_papers}
            chosen_label = st.selectbox("SELECT PAPER", list(lib_map.keys()), key="analyze_paper_pick")
            chosen_id    = lib_map[chosen_label]
            row = get_paper_by_id(chosen_id)
            if row:
                extracted_filename = row["filename"]
                extracted_text, was_truncated = truncate_for_llm(row["content"])
                final_words    = len(extracted_text.split())
                current_paper_id = chosen_id

                st.markdown(f"""
                <div class='metric-row'>
                    <div class='metric-chip'>📄 {row["filename"]}</div>
                    <div class='metric-chip'>Words: <span>{row["word_count"]:,}</span></div>
                    <div class='metric-chip'>Sent to model: <span>{final_words:,}</span></div>
                    <div class='metric-chip' style='color:#3fb68b; border-color:rgba(63,182,139,0.3)'>✓ From library</div>
                </div>
                """, unsafe_allow_html=True)

                if was_truncated:
                    st.warning(f"⚠️ Truncated to {final_words:,} words to fit token limit.")

                with st.expander("👁 Preview extracted text", expanded=False):
                    st.markdown(f"<div class='preview-block'>{extracted_text[:3000]}{'...' if len(extracted_text)>3000 else ''}</div>", unsafe_allow_html=True)

                user_input = extracted_text

        # ── Branch: Upload new ───────────────────────
        else:
            uploaded_file = st.file_uploader(
                label="upload",
                type=["pdf", "txt"],
                label_visibility="collapsed",
                help="Upload a PDF or TXT paper. It will be saved to your library automatically."
            )

            if uploaded_file is not None:
                with st.spinner(f"Extracting text from **{uploaded_file.name}**..."):
                    extracted_text = extract_text_from_file(uploaded_file)

                if extracted_text.strip():
                    extracted_filename = uploaded_file.name
                    original_words     = len(extracted_text.split())
                    extracted_text, was_truncated = truncate_for_llm(extracted_text)
                    final_words = len(extracted_text.split())

                    title_guess      = uploaded_file.name.replace(".pdf","").replace(".txt","").replace("_"," ").replace("-"," ").title()
                    current_paper_id = save_paper(uploaded_file.name, title_guess, extracted_text)

                    st.markdown(f"""
                    <div class='metric-row'>
                        <div class='metric-chip'>📄 {uploaded_file.name}</div>
                        <div class='metric-chip'>Original: <span>{original_words:,} words</span></div>
                        <div class='metric-chip'>Sent to model: <span>{final_words:,}</span></div>
                        <div class='metric-chip teal'>✓ Saved to library</div>
                    </div>
                    """, unsafe_allow_html=True)

                    if was_truncated:
                        st.warning(
                            f"⚠️ Paper is large ({original_words:,} words). "
                            f"Truncated to {final_words:,} words. "
                            "Abstract, Introduction and Conclusion are preserved."
                        )

                    with st.expander("👁 Preview extracted text", expanded=False):
                        st.markdown(f"<div class='preview-block'>{extracted_text[:3000]}{'...' if len(extracted_text)>3000 else ''}</div>", unsafe_allow_html=True)

                    user_input = extracted_text
                else:
                    st.warning("Could not extract text. Try a text-based PDF or .txt file.")
            else:
                st.markdown("""
                <div class='empty-state' style='padding:1.8rem;'>
                    <span class='empty-state-icon'>📂</span>
                    <div class='empty-state-title'>Drop your paper here</div>
                    <div class='empty-state-desc'>Supports <strong>PDF</strong> and <strong>TXT</strong> · Saved to library automatically</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        placeholder_map = {
            "📚 Generate Literature Review": "Enter a research topic.\n\nExample: 'Deep Learning for Medical Image Segmentation'",
            "💡 Research Suggestions": "Describe your research context or interest area.\n\nExample: 'I am studying federated learning for privacy-preserving healthcare AI...'",
        }
        user_input = st.text_area(
            "RESEARCH TOPIC / CONTEXT",
            placeholder=placeholder_map.get(selected_mode, "Enter your research topic..."),
            height=160
        )

    # Buttons
    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        run_clicked = st.button("▶ Analyze")
    with col_clear:
        if st.button("✕ Clear History"):
            st.session_state.history = []
            st.rerun()

    # ─────────────────────────────────────────────
    # Run Pipeline
    # ─────────────────────────────────────────────
    if run_clicked:
        if not user_input.strip():
            if selected_mode in PAPER_MODES:
                st.warning("Please upload a research paper (PDF or TXT) before analyzing.")
            else:
                st.warning("Please enter a research topic before analyzing.")
        else:
            with st.spinner("Research agents working..."):
                prompt = MODE_PROMPTS[selected_mode].format(query=user_input)
                initial_state: ResearchState = {
                    "query": user_input,
                    "mode": selected_mode,
                    "messages": [HumanMessage(content=prompt)],
                    "response": "",
                }
                result = workflow.invoke(initial_state)
                answer = result.get("response", "No response generated.")

                # Persist analysis to DB if a paper was uploaded
                if current_paper_id:
                    save_analysis(current_paper_id, selected_mode, answer)

                label = extracted_filename if extracted_filename else user_input[:80]
                st.session_state.history.append({
                    "mode": selected_mode,
                    "input": label + ("..." if len(label) == 80 else ""),
                    "answer": answer,
                })

            st.success("✓ Analysis complete — visit 💬 Ask Questions to query across all your papers.")

            mode_badge_map = {
                "📄 Summarize Paper":            ("badge-summarize", "SUMMARY"),
                "🔍 Extract Key Findings":       ("badge-findings",  "FINDINGS"),
                "📚 Generate Literature Review": ("badge-review",    "LIT REVIEW"),
                "💡 Research Suggestions":       ("badge-suggest",   "SUGGESTIONS"),
                "🔄 Full Pipeline":              ("badge-summarize", "FULL PIPELINE"),
            }
            badge_cls, badge_label = mode_badge_map.get(selected_mode, ("badge-summarize", "RESULT"))
            st.markdown(f"<div style='margin:1.2rem 0 0.4rem'><span class='mode-badge {badge_cls}'>{badge_label}</span></div>", unsafe_allow_html=True)
            st.markdown(f"<div class='result-card'>{answer.replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)
            st.download_button(
                label="⬇ Download Result",
                data=f"Mode: {selected_mode}\n\nInput:\n{user_input}\n\n{'='*60}\n\nResult:\n{answer}",
                file_name="research_result.txt",
                mime="text/plain"
            )

    # History
    if st.session_state.history:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<p class='sub-label'>Session History</p>", unsafe_allow_html=True)
        for i, item in enumerate(reversed(st.session_state.history)):
            with st.expander(f"{item['mode']}  ·  {item['input']}", expanded=False):
                st.markdown(f"<div class='result-card' style='margin-top:0'>{item['answer'].replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)
                st.download_button(
                    label="⬇ Download",
                    data=item["answer"],
                    file_name=f"research_result_{len(st.session_state.history)-i}.txt",
                    mime="text/plain",
                    key=f"dl_{i}"
                )

# ═══════════════════════════════════════════════
# TAB 1 — Q&A CHAT (HOME)
# ═══════════════════════════════════════════════
with tab_qa:

    # ── Library status banner ────────────────────
    qa_all_papers = get_all_papers()
    if qa_all_papers:
        titles   = "  ·  ".join(p["title"] for p in qa_all_papers[:3])
        overflow = f"  +{len(qa_all_papers)-3} more" if len(qa_all_papers) > 3 else ""
        st.markdown(f"""
        <div class='banner banner-teal'>
            📚 <strong>{len(qa_all_papers)} paper(s)</strong> in library &nbsp;·&nbsp; {titles}{overflow}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='banner banner-gold'>
            💡 No papers yet — upload one in <strong>🔬 Analyze</strong> to enable context-aware Q&amp;A.
        </div>
        """, unsafe_allow_html=True)

    # ── Chat messages ─────────────────────────────
    if st.session_state.qa_messages:
        for msg in st.session_state.qa_messages:
            ts = msg.get("ts", "")
            if msg["role"] == "user":
                st.markdown(f"""
                <div class='chat-wrap'>
                  <div class='chat-user'>
                    <div class='chat-user-inner'>
                      <div class='chat-user-bubble'>{msg["content"]}</div>
                      <div class='chat-ts'>{ts}</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='chat-wrap'>
                  <div class='chat-bot'>
                    <div class='chat-bot-avatar'>🔬</div>
                    <div class='chat-bot-inner'>
                      <div class='chat-bot-bubble'>{msg["content"].replace(chr(10), "<br>")}</div>
                      <div class='chat-ts'>{ts}</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
        c1, c2, _ = st.columns([2, 2, 8])
        with c1:
            st.download_button("⬇ Export chat", data="\n\n".join(
                f"{'You' if m['role']=='user' else 'Assistant'} [{m.get('ts','')}]: {m['content']}"
                for m in st.session_state.qa_messages
            ), file_name="research_chat.txt", mime="text/plain", key="dl_chat")
        with c2:
            if st.button("🗑 Clear chat", key="clr_chat"):
                st.session_state.qa_messages = []
                st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Input row ─────────────────────────────────
    q_col, btn_col = st.columns([5, 1])
    with q_col:
        question = st.text_input(
            label="YOUR QUESTION",
            placeholder="Ask anything about your papers, methodology, findings, comparisons…",
            key="qa_input_field"
        )
    with btn_col:
        st.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        ask_clicked = st.button("Ask ➤", use_container_width=True, key="ask_btn")

    # ── Resolve what to submit ────────────────────
    # Suggestion chips set qa_pending and rerun — pick it up here
    pending_q = st.session_state.get("qa_pending", "")
    if pending_q:
        del st.session_state["qa_pending"]
        final_q = pending_q
    elif ask_clicked and question.strip():
        final_q = question.strip()
    else:
        final_q = None

    # ── Generate answer ───────────────────────────
    if final_q:
        now = datetime.datetime.now().strftime("%H:%M")
        st.session_state.qa_messages.append({"role": "user", "content": final_q, "ts": now})

        with st.spinner("Searching papers and composing answer…"):
            all_db_papers = get_all_papers()
            if all_db_papers:
                per_paper_budget = max(400, 3500 // len(all_db_papers))
                paper_blocks = []
                for p in all_db_papers:
                    row = get_paper_by_id(p["id"])
                    if row:
                        snippet = " ".join(row["content"].split()[:per_paper_budget])
                        paper_blocks.append(
                            f"=== PAPER: {row['title']} (uploaded {row['uploaded_at']}) ===\n{snippet}"
                        )
                combined_context = "\n\n".join(paper_blocks)
                system_prompt = f"""You are a world-class research assistant and academic expert with deep knowledge across all scientific and scholarly domains.
You have access to a personal research library containing the papers listed below.

YOUR RESPONSIBILITIES:
- Answer the user's question with depth, precision, and scholarly rigour.
- Always ground your answer in the paper(s) provided when relevant — cite which paper each point comes from.
- If the question spans multiple papers, synthesise across them, highlighting agreements and contradictions.
- If the question goes beyond what the papers cover, clearly say so, then answer from your general expertise.
- Never give superficial or generic answers. Always go deep.

ANSWER FORMAT GUIDELINES:
- Start with a direct, concise answer to the question (2–3 sentences).
- Then elaborate with structured detail using headers or bullet points as appropriate.
- Include specific evidence: numbers, methods, findings, quotes from the papers where relevant.
- End with a brief synthesis or implication statement if the question warrants it.
- Use formal but accessible academic language.

--- RESEARCH LIBRARY ---
{combined_context}
--- END OF LIBRARY ---

Remember: cite which paper each piece of information comes from. Be thorough and analytical."""
            else:
                system_prompt = """You are a world-class research assistant and academic expert with deep knowledge across all scientific and scholarly domains.

Answer the user's research question with depth, precision, and scholarly rigour.
- Start with a direct answer, then elaborate with structured detail.
- Use headers, bullet points, and numbered lists where appropriate.
- Include specific examples, evidence, methodologies, or theoretical frameworks where relevant.
- End with implications or further considerations.
- Use formal but accessible academic language. Never give generic or surface-level answers."""

            recent_msgs = st.session_state.qa_messages[-12:]
            lc_messages = [HumanMessage(content=system_prompt)]
            for m in recent_msgs:
                lc_messages.append(
                    HumanMessage(content=m["content"]) if m["role"] == "user"
                    else AIMessage(content=m["content"])
                )
            try:
                answer_text = suggest_model.invoke(lc_messages).content
            except Exception as e:
                answer_text = f"⚠️ Error: {str(e)}"

        ans_ts = datetime.datetime.now().strftime("%H:%M")
        st.session_state.qa_messages.append({"role": "assistant", "content": answer_text, "ts": ans_ts})
        st.rerun()

# ═══════════════════════════════════════════════
# TAB 3 — PAPER LIBRARY
# ═══════════════════════════════════════════════
with tab_library:

    lib_papers = get_all_papers()

    if not lib_papers:
        st.markdown("""
        <div class='empty-state'>
            <span class='empty-state-icon'>📭</span>
            <div class='empty-state-title'>Your library is empty</div>
            <div class='empty-state-desc'>Upload a paper in <strong>🔬 Analyze</strong> to get started.<br>
            All uploaded papers are stored here and automatically used in Q&amp;A.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Summary row
        total_w = sum(p["word_count"] for p in lib_papers)
        st.markdown(f"""
        <div class='metric-row' style='margin-bottom:1.2rem;'>
            <div class='metric-chip teal'>📚 {len(lib_papers)} papers</div>
            <div class='metric-chip'>Total words: <span>{total_w:,}</span></div>
            <div class='metric-chip'>All used automatically in Q&amp;A ✓</div>
        </div>
        """, unsafe_allow_html=True)

        for paper in lib_papers:
            analyses     = get_analyses_for_paper(paper["id"])
            ana_count    = len(analyses)
            with st.expander(f"📄  {paper['title']}", expanded=False):

                # Paper meta card
                st.markdown(f"""
                <div class='paper-card' style='margin-bottom:0.8rem;'>
                    <div class='paper-card-title'>{paper["title"]}</div>
                    <div class='paper-card-meta'>
                        <span>📁 {paper["filename"]}</span>
                        <span>📝 {paper["word_count"]:,} words</span>
                        <span>🕐 {paper["uploaded_at"]}</span>
                        <span>🔍 {ana_count} analysis saved</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if st.button("🗑 Delete paper", key=f"libdel_{paper['id']}"):
                    delete_paper(paper["id"])
                    st.rerun()

                if analyses:
                    st.markdown(f"<span class='sub-label' style='margin-top:0.8rem;display:block;'>Saved analyses ({ana_count})</span>", unsafe_allow_html=True)
                    for ana in analyses:
                        st.markdown(f"""
                        <div style='background:var(--bg3);border:1px solid var(--border);border-radius:var(--radius-sm);
                                    padding:0.7rem 1rem;margin-bottom:0.5rem;'>
                            <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>
                                <span class='mode-badge badge-summarize'>{ana["mode"]}</span>
                                <span style='font-family:JetBrains Mono,monospace;font-size:0.7rem;color:var(--muted);'>{ana["created_at"]}</span>
                            </div>
                            <div style='font-size:0.85rem;line-height:1.7;color:var(--text2);max-height:180px;overflow-y:auto;'>
                                {ana["result"][:800].replace(chr(10),"<br>")}{"…" if len(ana["result"])>800 else ""}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        st.download_button(
                            "⬇ Download full analysis",
                            data=ana["result"],
                            file_name=f"analysis_{paper['id']}_{ana['created_at'][:10]}.txt",
                            mime="text/plain",
                            key=f"ana_dl_{paper['id']}_{ana['created_at']}"
                        )
