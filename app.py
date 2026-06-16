# app.py — KYC Compliance Platform (Agentic LangGraph Flow)
# ─────────────────────────────────────────────────────────────────────────────
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["DEEPFACE_HOME"] = r"E:\Agentic KYC"

import streamlit as st
import time
import tempfile
import traceback
import numpy as np
import cv2
from pathlib import Path

# Local imports
import model_preloader
model_preloader.start_preloading()

from domain_docs import DOMAIN_DOC_REQUIREMENTS, DOC_TYPE_META, get_welcome_messages
from enrichment_agent.config import DOMAIN_REQUIREMENTS

# Ensure dirs exist
os.makedirs("extracted_faces", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KYC Compliance Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — FULL THEME
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* ── Global Reset ── */
[data-testid="stHeader"]            { background: transparent !important; }
[data-testid="stSidebar"]           { display: none !important; }
[data-testid="collapsedControl"]    { display: none !important; }
footer                              { visibility: hidden; }
#MainMenu                           { display: none; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.block-container, .stApp {
    font-family: 'Outfit', sans-serif !important;
    background-color: #D5D5D5 !important;
    color: #212325 !important;
    padding-top: 0 !important;
}

.block-container {
    padding-top: 1rem !important;
    max-width: 100% !important;
}

/* ── Purpose Banner ── */
.purpose-banner {
    text-align: center;
    font-size: 0.78rem;
    color: #6b7280;
    letter-spacing: 2px;
    font-weight: 700;
    text-transform: uppercase;
    margin-bottom: 18px;
    margin-top: 4px;
}

/* ── Left Card ── */
.kyc-card {
    background: #ffffff;
    border-radius: 20px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.09);
    padding: 32px 28px;
    border: 1px solid #e8ecf0;
    min-height: 560px;
}
.kyc-card h2 {
    margin-top: 0;
    margin-bottom: 22px;
    color: #7A1D5D;
    font-weight: 800;
    font-size: 1.45rem;
}

/* ── Stepper ── */
.stepper-wrapper {
    display: flex;
    justify-content: space-between;
    margin-bottom: 28px;
    position: relative;
    padding: 0 12px;
}
.stepper-wrapper::before {
    content: '';
    position: absolute;
    top: 19px;
    left: 40px;
    right: 40px;
    height: 2px;
    background: #dde1e7;
    z-index: 1;
}
.stepper-wrapper::after {
    content: '';
    position: absolute;
    top: 19px;
    left: 40px;
    height: 2px;
    background: linear-gradient(90deg, #7A1D5D, #B83B8E);
    z-index: 2;
    transition: width 0.5s ease;
    width: var(--progress-width, 0%);
}
.stepper-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    position: relative;
    z-index: 3;
    flex: 1;
}
.step-counter {
    width: 40px; height: 40px;
    border-radius: 50%;
    background: #ffffff;
    border: 2px solid #dde1e7;
    display: flex; justify-content: center; align-items: center;
    font-weight: 700; color: #9ca3af;
    margin-bottom: 6px;
    font-size: 0.9rem;
    transition: all 0.35s ease;
}
.stepper-item.active   .step-counter {
    border-color: #7A1D5D; background: #7A1D5D; color: #fff;
    box-shadow: 0 0 0 4px rgba(122,29,93,0.18);
}
.stepper-item.completed .step-counter {
    border-color: #7A1D5D; background: #7A1D5D; color: #fff;
}
.step-name {
    font-size: 0.68rem; font-weight: 600; color: #9ca3af;
    text-align: center; letter-spacing: 0.3px;
}
.stepper-item.active   .step-name  { color: #7A1D5D; }
.stepper-item.completed .step-name { color: #374151; }

/* ── Doc Upload Cards ── */
.doc-upload-card {
    background: #f8fafc;
    border: 1.5px dashed #c4b5d0;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 16px;
    transition: border-color 0.2s, background 0.2s;
}
.doc-upload-card:hover {
    border-color: #7A1D5D;
    background: rgba(122,29,93,0.03);
}
.doc-upload-title {
    font-weight: 700;
    font-size: 0.95rem;
    color: #212325;
    margin-bottom: 2px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.doc-upload-sub {
    font-size: 0.78rem;
    color: #6b7280;
    margin-bottom: 10px;
}

/* ── File uploader override ── */
[data-testid="stFileUploader"] {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
}
[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #c4b5d0 !important;
    border-radius: 10px !important;
    background: #fff !important;
    padding: 14px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #7A1D5D !important;
    background: rgba(122,29,93,0.03) !important;
}

/* ── Buttons ── */
div.stButton > button:first-child {
    background: linear-gradient(135deg, #7A1D5D, #B83B8E) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px 28px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    width: 100% !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 14px rgba(122,29,93,0.25) !important;
    letter-spacing: 0.3px !important;
    margin-top: 8px !important;
}
div.stButton > button:first-child:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 22px rgba(122,29,93,0.38) !important;
}

/* ── Right Column — Chat Panel ── */
.chat-panel {
    background: #ffffff;
    border-radius: 20px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.09);
    padding: 24px 20px;
    border: 1px solid #e8ecf0;
    position: sticky;
    top: 20px;
}

/* ── Avatar Circle ── */
.avatar-wrap {
    width: 120px; height: 120px;
    border-radius: 50%;
    overflow: hidden;
    border: 3px solid #7A1D5D;
    box-shadow: 0 0 0 6px rgba(122,29,93,0.12), 0 8px 20px rgba(0,0,0,0.15);
    margin: 0 auto 18px auto;
    background: #D5D5D5;
    position: relative;
}
.avatar-wrap video, .avatar-wrap img {
    width: 100%; height: 100%;
    object-fit: cover;
    pointer-events: none;
}
.avatar-pulse {
    position: absolute;
    inset: -6px;
    border-radius: 50%;
    border: 2px solid rgba(122,29,93,0.3);
    animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse {
    0%,100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.08); opacity: 0.5; }
}

/* ── Chat feed ── */
.chat-feed {
    max-height: 420px;
    overflow-y: auto;
    padding-right: 4px;
    margin-top: 4px;
    scroll-behavior: smooth;
}
.chat-feed::-webkit-scrollbar { width: 4px; }
.chat-feed::-webkit-scrollbar-thumb { background: #e2e8f0; border-radius: 4px; }

/* ── Agent Bubble ── */
.agent-bubble {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 16px;
    margin: 10px 0 4px 0;
    font-size: 0.88rem;
    line-height: 1.55;
    color: #212325 !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    animation: bubbleIn 0.25s ease;
}
@keyframes bubbleIn {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}
.agent-label {
    font-size: 0.68rem;
    font-weight: 800;
    color: #7A1D5D;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 5px;
}
.cursor-blink {
    display: inline-block;
    width: 2px; height: 14px;
    background: #7A1D5D;
    margin-left: 2px;
    vertical-align: middle;
    animation: blink 0.8s step-end infinite;
}
@keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0; } }

/* ── Verdict cards ── */
.verdict-card {
    border-radius: 14px;
    padding: 18px 20px;
    text-align: center;
    font-weight: 700;
    font-size: 1.15rem;
    margin: 18px 0;
    border: 2px solid;
}
.verdict-approve {
    background: rgba(22,163,74,0.08);
    border-color: #16a34a;
    color: #15803d;
}
.verdict-reject {
    background: rgba(220,38,38,0.08);
    border-color: #dc2626;
    color: #b91c1c;
}
.verdict-review {
    background: rgba(217,119,6,0.08);
    border-color: #d97706;
    color: #b45309;
}

/* ── Check list ── */
.check-row {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 0.88rem;
    color: #374151;
}
.check-row:last-child { border-bottom: none; }

/* ── Missing fields form ── */
.missing-field-ask {
    background: rgba(122,29,93,0.04);
    border: 1px solid rgba(122,29,93,0.2);
    border-radius: 12px;
    padding: 16px 18px;
    margin: 14px 0;
}
.missing-field-ask p {
    font-size: 0.88rem;
    color: #4b5563;
    margin: 0 0 10px 0;
}

/* ── Camera input ── */
[data-testid="stCameraInput"] {
    border-radius: 14px !important;
    overflow: hidden;
    border: 2px dashed #c4b5d0 !important;
}

/* ── Spinner override ── */
[data-testid="stSpinner"] { color: #7A1D5D !important; }

/* ── Progress spinner animation ── */
.processing-indicator {
    display: flex;
    align-items: center;
    gap: 10px;
    background: rgba(122,29,93,0.06);
    border: 1px solid rgba(122,29,93,0.15);
    border-radius: 10px;
    padding: 12px 16px;
    margin: 10px 0;
    font-size: 0.87rem;
    color: #7A1D5D;
    font-weight: 600;
}
.dot-pulse {
    display: flex; gap: 5px;
}
.dot-pulse span {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #7A1D5D;
    animation: dotPulse 1.2s ease-in-out infinite;
}
.dot-pulse span:nth-child(2) { animation-delay: 0.2s; }
.dot-pulse span:nth-child(3) { animation-delay: 0.4s; }
@keyframes dotPulse {
    0%,80%,100% { transform: scale(0.7); opacity: 0.4; }
    40%         { transform: scale(1.1); opacity: 1; }
}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div {
    border-radius: 10px !important;
}

/* ── Text inputs ── */
[data-testid="stTextInput"] > div > input {
    border-radius: 10px !important;
    border-color: #dde1e7 !important;
    font-family: 'Outfit', sans-serif !important;
}
[data-testid="stTextInput"] > div > input:focus {
    border-color: #7A1D5D !important;
    box-shadow: 0 0 0 3px rgba(122,29,93,0.12) !important;
}

/* ── Number input ── */
[data-testid="stNumberInput"] > div > div > input {
    border-radius: 10px !important;
    font-family: 'Outfit', sans-serif !important;
}

/* ── Success ── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
}

/* ── Scrollbar global ── */
* { scrollbar-width: thin; scrollbar-color: #e2e8f0 transparent; }

/* ── Style the two main KYC columns as cards ── */
/* Target the first and second column blocks directly */
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child > [data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] {
    background: #ffffff;
    border-radius: 20px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.09);
    padding: 28px 26px !important;
    border: 1px solid #e8ecf0;
    min-height: 540px;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] {
    background: #ffffff;
    border-radius: 20px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.09);
    padding: 20px 18px !important;
    border: 1px solid #e8ecf0;
    position: sticky;
    top: 20px;
}

/* Hide Streamlit's default empty element placeholders */
[data-testid="stEmpty"] { display: none !important; }

/* ── Chat collapsible items ── */
details.chat-history-item {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    background: #f8fafc;
    margin-bottom: 8px;
    padding: 8px 12px;
    transition: all 0.25s ease;
}
details.chat-history-item:hover {
    border-color: #7A1D5D;
    box-shadow: 0 4px 12px rgba(122,29,93,0.06);
}
details.chat-history-item[open] {
    background: #ffffff;
    border-color: #7A1D5D;
}
details.chat-history-item summary {
    font-size: 0.82rem;
    font-weight: 700;
    color: #7A1D5D;
    cursor: pointer;
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    outline: none;
}
details.chat-history-item summary::-webkit-details-marker {
    display: none !important;
}
details.chat-history-item summary::marker {
    display: none !important;
}
details.chat-history-item summary::after {
    content: '▼';
    font-size: 0.65rem;
    color: #7A1D5D;
    transition: transform 0.2s;
}
details.chat-history-item[open] summary::after {
    transform: rotate(180deg);
}
.chat-history-item-content {
    margin-top: 8px;
    padding: 2px 4px;
}
.chat-history-item-content .agent-bubble {
    margin: 0 !important;
    padding: 8px 12px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.chat-history-item-content .agent-bubble .agent-label {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def render_stepper(current_step: int, total_steps: int = 4):
    steps = [
        ("1", "ID Upload"),
        ("2", "Live Selfie"),
        ("3", "Processing"),
        ("4", "Verdict"),
    ]
    progress_pct = max(0, ((current_step - 1) / (total_steps - 1)) * 100)

    html = f'<div class="stepper-wrapper" style="--progress-width:{progress_pct}%;">'
    for i, (num, name) in enumerate(steps):
        idx = i + 1
        if idx < current_step:
            cls, display = "completed", "✓"
        elif idx == current_step:
            cls, display = "active", num
        else:
            cls, display = "", num
        html += (
            f'<div class="stepper-item {cls}">'
            f'<div class="step-counter">{display}</div>'
            f'<div class="step-name">{name}</div>'
            f'</div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_avatar(state: str = "idle"):
    """Renders the circular avatar (video or image)."""
    if state == "speaking":
        media_html = (
            f'<video autoplay loop muted playsinline>'
            f'<source src="/app/static/KYC_Agent_Speaking.mp4" type="video/mp4">'
            f'</video>'
        )
    elif state == "thinking":
        media_html = (
            f'<video autoplay loop muted playsinline>'
            f'<source src="/app/static/KYC_Agent_Thinking.mp4" type="video/mp4">'
            f'</video>'
        )
    else:  # "idle"
        media_html = (
            f'<img src="/app/static/KYC_Agent_Idle.png" style="width:100%; height:100%; object-fit:cover;">'
        )

    st.markdown(
        f'<div class="avatar-wrap">'
        f'<div class="avatar-pulse"></div>'
        f'{media_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_bubble(text: str, with_cursor: bool = False) -> str:
    cursor_html = '<span class="cursor-blink"></span>' if with_cursor else ""
    import re
    # Convert markdown **bold** and *italic* to standard HTML tags so they parse inside HTML blocks
    html_text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
    html_text = re.sub(r'\*(.*?)\*', r'<em>\1</em>', html_text)
    return (
        f'<div class="agent-bubble">'
        f'<div class="agent-label">KYC Agent</div>'
        f'{html_text}{cursor_html}'
        f'</div>'
    )


def stream_message_to(container, text: str, delay: float = 0.07):
    """Word-by-word streaming into a Streamlit empty() container."""
    words = text.split()
    displayed = ""
    for i, word in enumerate(words):
        displayed += word + " "
        container.markdown(render_bubble(displayed.rstrip(), with_cursor=True), unsafe_allow_html=True)
        time.sleep(delay)
    container.markdown(render_bubble(text), unsafe_allow_html=True)


def is_relevant_message(msg: str) -> bool:
    """Filters out background/technical 'how' messages, keeping only 'what' results."""
    how_keywords = [
        "reading your documents",
        "performing biometric verification",
        "performing compliance screening",
        "running financial profile",
        "cross-referencing your data",
        "fetching ",
        "fusing risk signals",
        "running business rules engine"
    ]
    msg_lower = msg.lower()
    for kw in how_keywords:
        if kw in msg_lower:
            return False
    if msg_lower.startswith("🔍 analysing"):
        return False
    return True


def get_message_heading(msg: str) -> str:
    """Returns a user-friendly heading for each agent compliance log update."""
    msg_lower = msg.lower()
    
    if "processed" in msg_lower or "identified as" in msg_lower:
        return "📄 Document Classification"
    if "integrity" in msg_lower:
        return "🛡️ Document Integrity Checks"
    if "biometric" in msg_lower or "face match" in msg_lower or "selfie" in msg_lower:
        return "🧬 Biometric Face Verification"
    if "pep screening" in msg_lower or "sanctions screening" in msg_lower or "pep/sanctions cross-check" in msg_lower:
        return "🕵️ Compliance Registry Check"
    if "geolocation" in msg_lower or "ip check" in msg_lower or "ip & geolocation" in msg_lower:
        return "📍 Location & IP Audit"
    if "risk assessment narrative" in msg_lower or "narrative:" in msg_lower:
        return "📝 Risk Narrative Summary"
    if "income profile" in msg_lower or "consistency:" in msg_lower:
        return "💵 Income Profile Analysis"
    if "debt-to-income" in msg_lower or "dti" in msg_lower:
        return "📊 Debt-to-Income Audit"
    if "financial risk score" in msg_lower or "financial risk rating" in msg_lower:
        return "📈 Financial Risk Rating"
    if "auto-enriched" in msg_lower:
        return "🔗 Profile Enrichment"
    if "details still needed" in msg_lower or "complete your profile" in msg_lower or "fill in the fields" in msg_lower:
        return "📋 Profile Completeness"
    if "risk fusion" in msg_lower:
        return "⚖️ Global Risk Fusion"
    if "kyc decision" in msg_lower or "decision:" in msg_lower:
        return "🏛️ Final Compliance Decision"
        
    return "📢 KYC Agent Update"


def render_details_bubble(msg: str, is_open: bool, with_cursor: bool = False) -> str:
    """Renders a single message wrapped inside its own styled collapsible details tag."""
    heading = get_message_heading(msg)
    bubble = render_bubble(msg, with_cursor=with_cursor)
    open_attr = "open" if is_open else ""
    return (
        f'<details {open_attr} class="chat-history-item">'
        f'<summary>{heading}</summary>'
        f'<div class="chat-history-item-content">{bubble}</div>'
        f'</details>'
    )


def render_right_column(container, avatar_state: str, chat_messages: list, streaming_text: str = None):
    """Renders the entire right column (avatar + chat feed) in one markdown block to prevent Streamlit white tabs."""
    # Filter messages to only include relevant 'what' results
    relevant_msgs = [m for m in chat_messages if is_relevant_message(m)]
    
    older_messages = []
    latest_message = None

    if streaming_text:
        older_messages = list(relevant_msgs)
        latest_message = streaming_text
    else:
        if relevant_msgs:
            older_messages = list(relevant_msgs[:-1])
            latest_message = relevant_msgs[-1]
        else:
            older_messages = []
            latest_message = None

    # Render each message under its own collapsible card
    html_items = []
    for m in older_messages:
        html_items.append(render_details_bubble(m, is_open=False))
    if latest_message:
        html_items.append(render_details_bubble(latest_message, is_open=True, with_cursor=bool(streaming_text)))
        
    bubbles_html = "".join(html_items)

    if avatar_state == "speaking":
        media_html = (
            f'<video autoplay loop muted playsinline style="width:100%; height:100%; object-fit:cover; pointer-events:none;">'
            f'<source src="/app/static/KYC_Agent_Speaking.mp4" type="video/mp4">'
            f'</video>'
        )
    elif avatar_state == "thinking":
        media_html = (
            f'<video autoplay loop muted playsinline style="width:100%; height:100%; object-fit:cover; pointer-events:none;">'
            f'<source src="/app/static/KYC_Agent_Thinking.mp4" type="video/mp4">'
            f'</video>'
        )
    else:  # "idle"
        media_html = (
            f'<img src="/app/static/KYC_Agent_Idle.png" style="width:100%; height:100%; object-fit:cover; pointer-events:none;">'
        )

    # Flat layout block template
    html_content = (
        f'<div class="chat-panel">'
        f'<div class="avatar-wrap">'
        f'<div class="avatar-pulse"></div>'
        f'{media_html}'
        f'</div>'
        f'<div style="text-align:center; font-size:0.75rem; font-weight:700; color:#7A1D5D; text-transform:uppercase; letter-spacing:1px; margin-bottom:10px;">KYC Agent</div>'
        f'<div class="chat-feed">{bubbles_html}</div>'
        f'</div>'
    )

    container.markdown(html_content, unsafe_allow_html=True)


def stream_new_messages(container, new_msgs: list, existing_msgs: list, delay: float = 0.07) -> list:
    """Streams a list of new messages word-by-word with speaking animation, updating existing messages list."""
    current_msgs = list(existing_msgs)
    for msg in new_msgs:
        words = msg.split()
        displayed = ""
        for word in words:
            displayed += word + " "
            render_right_column(container, "speaking", current_msgs, streaming_text=displayed.rstrip())
            time.sleep(delay)
        current_msgs.append(msg)
        render_right_column(container, "speaking", current_msgs)
        time.sleep(0.2)  # brief pause after finishing a message
    return current_msgs


def check_and_stream_pending_messages(container):
    """Checks for pending messages and streams them in the right column container."""
    pending = st.session_state.get("kyc_pending_messages", [])
    chat_msgs = st.session_state.get("kyc_chat", [])
    
    if pending:
        # Stream all pending messages
        updated_msgs = stream_new_messages(container, pending, chat_msgs)
        st.session_state.kyc_chat = updated_msgs
        st.session_state.kyc_pending_messages = []
        
        # Determine next avatar state and set it
        next_avatar = st.session_state.get("kyc_next_avatar", "idle")
        st.session_state.kyc_avatar = next_avatar
        if "kyc_next_avatar" in st.session_state:
            del st.session_state.kyc_next_avatar
        
        # Render the final state statically
        render_right_column(container, next_avatar, updated_msgs)
    else:
        # Just render statically with current session state
        avatar_state = st.session_state.get("kyc_avatar", "idle")
        render_right_column(container, avatar_state, chat_msgs)


def reset_kyc_state(domain: str, purpose_title: str):
    """Reset all session state for a fresh KYC session."""
    welcome_msgs = get_welcome_messages(domain, purpose_title)
    st.session_state.update({
        "kyc_step": 0,
        "kyc_domain": domain,
        "kyc_purpose": purpose_title,
        "kyc_chat": [],
        "kyc_pending_messages": welcome_msgs,
        "kyc_next_avatar": "idle",
        "kyc_avatar": "speaking",
        "kyc_orchestrator_result": None,
        "kyc_uploaded_paths": {},
        "kyc_selfie_path": None,
        "kyc_selfie_left_path": None,
        "kyc_selfie_right_path": None,
        "kyc_selfie_sub_step": 0,
        "kyc_selfie_center_val": None,
        "kyc_selfie_left_val": None,
        "kyc_selfie_right_val": None,
        "kyc_user_ip": st.session_state.get("kyc_user_ip", "127.0.0.1"),
    })


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE BOOTSTRAP
# ─────────────────────────────────────────────────────────────────────────────

if "kyc_step" not in st.session_state:
    st.session_state.kyc_step = -1  # -1 = uninitialised

if "kyc_user_ip" not in st.session_state:
    try:
        # Retrieve the native client IP
        st.session_state.kyc_user_ip = st.context.ip_address
    except Exception:
        st.session_state.kyc_user_ip = "122.161.50.231"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN KYC PAGE
# ─────────────────────────────────────────────────────────────────────────────

def kyc_verification_page(domain: str, purpose_title: str):
    """
    The core KYC verification experience.
    Left: form/upload/step content
    Right: avatar + agent chat narration
    """
    # ── Init / domain change ─────────────────────────────────────────────────
    if (
        st.session_state.get("kyc_step", -1) < 0
        or st.session_state.get("kyc_domain") != domain
    ):
        reset_kyc_state(domain, purpose_title)

    step = st.session_state.kyc_step
    doc_reqs = DOMAIN_DOC_REQUIREMENTS.get(domain, {})
    all_doc_keys = doc_reqs.get("primary", []) + doc_reqs.get("additional", [])

    # ── Purpose banner ───────────────────────────────────────────────────────
    st.markdown(
        f'<div class="purpose-banner">KYC Purpose: {purpose_title}</div>',
        unsafe_allow_html=True,
    )

    # ── Split layout ─────────────────────────────────────────────────────────
    col_left, col_right = st.columns([0.63, 0.37], gap="large")

    # ════════════════════════════════════════════════════════════════════════
    # RIGHT COLUMN — Avatar + Agent Chat
    # ════════════════════════════════════════════════════════════════════════
    with col_right:
        right_container = st.empty()
        check_and_stream_pending_messages(right_container)

    # ════════════════════════════════════════════════════════════════════════
    # LEFT COLUMN — Steps
    # ════════════════════════════════════════════════════════════════════════
    with col_left:
        # ── KYC Card header (rendered as one block) ──────────────────────────
        st.markdown(
            '<h2 style="margin-top:0; margin-bottom:22px; color:#7A1D5D; font-weight:800; font-size:1.45rem;">🛡️ KYC Verification</h2>',
            unsafe_allow_html=True,
        )

        if step >= 1:
            render_stepper(step)

        # ─── STEP 0 — Welcome / Start ────────────────────────────────────────
        if step == 0:
            st.markdown(
                f"""
                <div style="text-align:center; padding: 30px 10px 10px 10px;">
                    <div style="font-size: 3rem; margin-bottom: 12px;">🛡️</div>
                    <h3 style="color:#7A1D5D; font-weight:800; font-size:1.5rem; margin:0 0 10px 0;">
                        Welcome to KYC Verification
                    </h3>
                    <p style="color:#6b7280; font-size:0.95rem; max-width:380px; margin:0 auto 24px auto; line-height:1.6;">
                        Verify your identity for <strong>{purpose_title}</strong>. 
                        The agent on the right will guide you step by step.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Show what docs are needed
            docs_html = ""
            for doc_key in all_doc_keys:
                meta = DOC_TYPE_META.get(doc_key, {})
                docs_html += (
                    f'<div style="display:flex; align-items:center; gap:10px; padding:6px 0; '
                    f'border-bottom:1px solid #f1f5f9; font-size:0.88rem; color:#374151;">'
                    f'{meta.get("icon","📄")} <strong>{meta.get("label","Document")}</strong>'
                    f'<span style="color:#9ca3af; font-size:0.8rem;">— {meta.get("sublabel","")}</span>'
                    f'</div>'
                )

            st.markdown(
                f"""
                <div style="margin: 0 0 20px 0; background:#f8fafc; border-radius:12px; 
                            border:1px solid #e2e8f0; padding:16px 18px;">
                    <div style="font-size:0.8rem; font-weight:700; color:#7A1D5D; 
                                text-transform:uppercase; letter-spacing:0.5px; margin-bottom:10px;">
                        Documents Required
                    </div>
                    {docs_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("Begin KYC Verification →", use_container_width=True):
                st.session_state.kyc_step = 1
                st.rerun()

        # ─── STEP 1 — Document Upload ─────────────────────────────────────────
        elif step == 1:
            st.markdown(
                '<div style="margin-bottom:20px;">'
                '<p style="color:#6b7280; font-size:0.9rem; margin:0;">'
                'Upload clear scans or photos of the following documents. '
                'Each should be a single file — front and back combined (or just front if only one side applies).'
                '</p></div>',
                unsafe_allow_html=True,
            )

            uploaded_files: dict = {}

            for doc_key in all_doc_keys:
                meta = DOC_TYPE_META.get(doc_key, {})
                st.markdown(
                    f'<div class="doc-upload-card">'
                    f'<div class="doc-upload-title">{meta.get("icon","📄")} {meta.get("label","Document")}</div>'
                    f'<div class="doc-upload-sub">{meta.get("sublabel","")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                uploaded = st.file_uploader(
                    f"Upload {meta.get('label', 'document')}",
                    key=f"upload_{doc_key}",
                    type=meta.get("accept", ["png", "jpg", "jpeg", "pdf"]),
                    help=meta.get("help", ""),
                    label_visibility="collapsed",
                )
                if uploaded:
                    uploaded_files[doc_key] = uploaded

            st.markdown('<div style="margin-top:16px;"></div>', unsafe_allow_html=True)

            primary_keys = doc_reqs.get("primary", [])
            all_primary_uploaded = all(k in uploaded_files for k in primary_keys)

            if st.button("Continue → Capture Selfie", use_container_width=True):
                if not all_primary_uploaded:
                    missing_labels = [
                        DOC_TYPE_META.get(k, {}).get("label", k)
                        for k in primary_keys
                        if k not in uploaded_files
                    ]
                    st.error(f"Please upload required documents: {', '.join(missing_labels)}")
                else:
                    # Save uploaded files to temp paths
                    saved_paths = {}
                    for doc_key, uf in uploaded_files.items():
                        ext = Path(uf.name).suffix or ".jpg"
                        tmp = tempfile.NamedTemporaryFile(
                            delete=False, suffix=ext,
                            prefix=f"kyc_{doc_key}_"
                        )
                        tmp.write(uf.read())
                        tmp.close()
                        saved_paths[doc_key] = tmp.name

                    st.session_state.kyc_uploaded_paths = saved_paths
                    st.session_state.kyc_step = 2
                    
                    new_msg = (
                        "Documents received! 📄 I'm reading your documents in the background. "
                        "While that's happening, please take a live selfie below so I can verify your identity."
                    )
                    st.session_state.kyc_pending_messages = [new_msg]
                    st.session_state.kyc_next_avatar = "idle"
                    st.rerun()

        # ─── STEP 2 — Selfie ─────────────────────────────────────────────────
        elif step == 2:
            sub_step = st.session_state.get("kyc_selfie_sub_step", 0)

            st.markdown(
                '<h4 style="color:#7A1D5D; margin-top:0; margin-bottom:6px;">'
                'Liveness & Selfie Verification</h4>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p style="color:#6b7280; font-size:0.88rem; margin-bottom:12px;">'
                'To verify your identity and confirm liveness, please capture three views. '
                'Follow the directions below to complete the face alignment verification.'
                '</p>',
                unsafe_allow_html=True,
            )

            # ── Pose progress badges ──
            center_status = "active" if sub_step == 0 else ("completed" if sub_step > 0 else "")
            left_status   = "active" if sub_step == 1 else ("completed" if sub_step > 1 else "")
            right_status  = "active" if sub_step == 2 else ("completed" if sub_step > 2 else "")

            def get_badge_html(name, status):
                if status == "completed":
                    return f'<span style="background:#16a34a; color:#fff; padding:4px 10px; border-radius:12px; font-weight:700; font-size:0.75rem;">✓ {name}</span>'
                elif status == "active":
                    return f'<span style="background:#7A1D5D; color:#fff; padding:4px 10px; border-radius:12px; font-weight:700; font-size:0.75rem; box-shadow:0 0 0 3px rgba(122,29,93,0.2);">🟢 {name}</span>'
                else:
                    return f'<span style="background:#dde1e7; color:#9ca3af; padding:4px 10px; border-radius:12px; font-weight:700; font-size:0.75rem;">{name}</span>'

            st.markdown(
                f'<div style="display:flex; justify-content:center; gap:12px; margin-bottom:18px; '
                f'background:#f1f5f9; padding:8px; border-radius:14px; border:1px solid #e2e8f0;">'
                f'{get_badge_html("1. Center Look", center_status)}'
                f'{get_badge_html("2. Look Left",   left_status)}'
                f'{get_badge_html("3. Look Right",  right_status)}'
                f'</div>',
                unsafe_allow_html=True,
            )

            if sub_step < 3:
                prompt_texts = [
                    "Look directly at the camera and take a selfie.",
                    "Turn your head slightly to the left and capture a selfie.",
                    "Turn your head slightly to the right and capture a selfie.",
                ]
                st.markdown(
                    f'<div style="background:rgba(122,29,93,0.04); border-left:4px solid #7A1D5D; '
                    f'padding:12px 16px; border-radius:0 10px 10px 0; margin-bottom:16px;">'
                    f'<strong style="color:#7A1D5D; font-size:0.92rem;">Action Required:</strong><br>'
                    f'<span style="font-size:0.88rem; color:#4b5563;">{prompt_texts[sub_step]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                selfie = st.camera_input(
                    prompt_texts[sub_step],
                    key=f"selfie_cap_{sub_step}",
                    label_visibility="collapsed",
                )

                if selfie:
                    if sub_step == 0:
                        st.session_state.kyc_selfie_center_val = selfie.getvalue()
                        st.session_state.kyc_selfie_sub_step = 1
                        st.session_state.kyc_pending_messages = [
                            "Center view recorded! 🟢 Now turn your head slightly to the left and capture a selfie."
                        ]
                    elif sub_step == 1:
                        st.session_state.kyc_selfie_left_val = selfie.getvalue()
                        st.session_state.kyc_selfie_sub_step = 2
                        st.session_state.kyc_pending_messages = [
                            "Left angle recorded! 🟢 Finally, turn your head slightly to the right and capture a selfie."
                        ]
                    elif sub_step == 2:
                        st.session_state.kyc_selfie_right_val = selfie.getvalue()
                        st.session_state.kyc_selfie_sub_step = 3
                        st.session_state.kyc_pending_messages = [
                            "Right angle recorded! 🟢 All three poses captured. You can now submit your verification."
                        ]
                    st.session_state.kyc_next_avatar = "idle"
                    st.rerun()

            else:
                # All 3 captured — show thumbnails and Submit / Retake
                st.markdown(
                    '<div style="background:rgba(22,163,74,0.04); border-left:4px solid #16a34a; '
                    'padding:12px 16px; border-radius:0 10px 10px 0; margin-bottom:18px;">'
                    '<strong style="color:#15803d; font-size:0.92rem;">Liveness capture complete!</strong><br>'
                    '<span style="font-size:0.88rem; color:#4b5563;">All three biometric poses have been recorded. Click submit to proceed.</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                t_cols = st.columns(3)
                labels = ["Center Look", "Left Pose", "Right Pose"]
                vals = [
                    st.session_state.get("kyc_selfie_center_val"),
                    st.session_state.get("kyc_selfie_left_val"),
                    st.session_state.get("kyc_selfie_right_val"),
                ]
                for idx, col in enumerate(t_cols):
                    with col:
                        st.markdown(
                            f'<div style="text-align:center; font-size:0.75rem; font-weight:700; '
                            f'color:#374151; margin-bottom:6px;">{labels[idx]}</div>',
                            unsafe_allow_html=True,
                        )
                        if vals[idx]:
                            st.image(vals[idx], use_container_width=True)

                st.markdown('<div style="margin-top:16px;"></div>', unsafe_allow_html=True)

                btn_col1, btn_col2 = st.columns([0.7, 0.3])
                with btn_col1:
                    if st.button("Submit & Begin Verification →", use_container_width=True):
                        # Save all three selfies to temp files
                        tmp_c = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg", prefix="kyc_center_")
                        tmp_c.write(st.session_state.kyc_selfie_center_val); tmp_c.close()

                        tmp_l = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg", prefix="kyc_left_")
                        tmp_l.write(st.session_state.kyc_selfie_left_val); tmp_l.close()

                        tmp_r = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg", prefix="kyc_right_")
                        tmp_r.write(st.session_state.kyc_selfie_right_val); tmp_r.close()

                        st.session_state.kyc_selfie_path       = tmp_c.name
                        st.session_state.kyc_selfie_left_path  = tmp_l.name
                        st.session_state.kyc_selfie_right_path = tmp_r.name

                        new_msg = (
                            "Selfies submitted! ✅ Running the full verification pipeline — "
                            "document analysis, biometrics, compliance screening, and risk assessment. "
                            "Please wait while I process everything..."
                        )
                        st.session_state.kyc_pending_messages = [new_msg]
                        st.session_state.kyc_next_avatar = "thinking"
                        st.session_state.kyc_step = 3
                        st.rerun()

                with btn_col2:
                    if st.button("🔄 Retake", use_container_width=True):
                        st.session_state.kyc_selfie_sub_step  = 0
                        st.session_state.kyc_selfie_center_val = None
                        st.session_state.kyc_selfie_left_val   = None
                        st.session_state.kyc_selfie_right_val  = None
                        st.session_state.kyc_pending_messages = [
                            "Resetting selfie captures. Look directly at the camera and take your center selfie."
                        ]
                        st.session_state.kyc_next_avatar = "idle"
                        st.rerun()

        # ─── STEP 3 — Processing (Orchestrator) ──────────────────────────────
        elif step == 3:
            st.markdown(
                '<h4 style="color:#7A1D5D; margin-top:0; margin-bottom:8px;">'
                'Verification in Progress</h4>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p style="color:#6b7280; font-size:0.88rem; margin-bottom:20px;">'
                'The KYC agent is running your complete verification. Follow the updates in the chat on the right.'
                '</p>',
                unsafe_allow_html=True,
            )

            # Animated processing indicator
            st.markdown(
                '<div class="processing-indicator">'
                '<div class="dot-pulse"><span></span><span></span><span></span></div>'
                'Running agentic KYC pipeline — please do not close this tab.'
                '</div>',
                unsafe_allow_html=True,
            )

            progress_bar = st.progress(0, text="Initialising orchestrator...")

            try:
                # Wait for model preloading to finish in case it is still active
                preloader_status = model_preloader.get_status()
                if not preloader_status["completed"] and not preloader_status["error"]:
                    status_container = st.empty()
                    while not preloader_status["completed"] and not preloader_status["error"]:
                        status_container.markdown(
                            f'<div class="processing-indicator">'
                            f'<div class="dot-pulse"><span></span><span></span><span></span></div>'
                            f'Preparing verification engine — please wait...'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        time.sleep(0.5)
                        preloader_status = model_preloader.get_status()
                    status_container.empty()

                from orchestrator import (
                    document_processing_node,
                    identity_compliance_node,
                    financial_assessment_node,
                    enrichment_node,
                    risk_fusion_node,
                    decision_node,
                    KYCOrchestratorState,
                )

                initial_state: KYCOrchestratorState = {
                    "domain": domain,
                    "purpose_title": purpose_title,
                    "uploaded_doc_paths": st.session_state.get("kyc_uploaded_paths", {}),
                    "selfie_path":       st.session_state.get("kyc_selfie_path", ""),
                    "selfie_left_path":  st.session_state.get("kyc_selfie_left_path", ""),
                    "selfie_right_path": st.session_state.get("kyc_selfie_right_path", ""),
                    "user_ip": st.session_state.get("kyc_user_ip", "127.0.0.1"),
                    "agent_messages": [],
                    "errors": [],
                }

                # Node labels for progress display
                node_labels = [
                    "Reading documents...",
                    "Verifying identity & compliance...",
                    "Running financial assessment...",
                    "Enriching profile data...",
                    "Fusing risk signals...",
                    "Computing final decision...",
                ]

                # Run sequential nodes up to Enrichment (Node 4)
                state = dict(initial_state)

                progress_bar.progress(15, text=node_labels[0])
                state.update(document_processing_node(state))

                progress_bar.progress(35, text=node_labels[1])
                state.update(identity_compliance_node(state))

                progress_bar.progress(55, text=node_labels[2])
                state.update(financial_assessment_node(state))

                progress_bar.progress(75, text=node_labels[3])
                state.update(enrichment_node(state))

                # Check if user details are needed for enrichment
                need_user_input = state.get("need_user_input", [])
                compiled = {**(state.get("current_data") or {}), **(state.get("enriched_data") or {})}
                enriched_field_names = [t["field"] for t in state.get("enrichment_tasks", []) if t.get("status") == "SUCCESS"]
                fields_still_needed = [f for f in need_user_input if compiled.get(f) is None or compiled.get(f) == ""]
                fields_still_needed = [f for f in fields_still_needed if f not in enriched_field_names]

                if fields_still_needed:
                    progress_bar.progress(100, text="Awaiting additional info...")
                    state["agent_paused"] = True
                else:
                    state["agent_paused"] = False
                    # Run Risk Fusion (Node 5)
                    progress_bar.progress(85, text=node_labels[4])
                    state.update(risk_fusion_node(state))

                    # Run Decision (Node 6)
                    progress_bar.progress(95, text=node_labels[5])
                    state.update(decision_node(state))
                    progress_bar.progress(100, text="Complete!")

                    # Persist KYC details in Neo4j
                    try:
                        from neo4j_integration import save_kyc_to_neo4j
                        save_kyc_to_neo4j(state)
                    except Exception as e:
                        print(f"Failed to save to Neo4j: {e}")

                st.session_state.kyc_orchestrator_result = state

                # Queue orchestrator agent messages for streaming in right column
                agent_msgs = state.get("agent_messages", [])
                st.session_state.kyc_pending_messages = agent_msgs
                st.session_state.kyc_next_avatar = "idle"
                st.session_state.kyc_step = 4
                st.rerun()

            except Exception as exc:
                st.error(f"Orchestrator encountered an error: {exc}")
                st.code(traceback.format_exc())
                if st.button("Retry from Start", use_container_width=True):
                    reset_kyc_state(domain, purpose_title)
                    st.rerun()

        # ─── STEP 4 — Verdict + Missing fields ───────────────────────────────
        elif step == 4:
            result = st.session_state.get("kyc_orchestrator_result")
            if not result:
                st.warning("No verification result found. Please restart.")
                if st.button("Start Over", use_container_width=True):
                    reset_kyc_state(domain, purpose_title)
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
                return

            verdict = result.get("final_verdict", "HUMAN_REVIEW")
            fusion_score = result.get("fusion_score", 0.0)
            verdict_reasons = result.get("verdict_reasons", [])
            need_user_input = result.get("need_user_input", [])
            enriched_data = result.get("enriched_data", {})
            current_data = result.get("current_data", {})

            # Check if agent is paused for details
            agent_paused = result.get("agent_paused", False)

            # ── Verdict banner ────────────────────────────────────────────────
            if not agent_paused:
                if verdict == "APPROVE":
                    verdict_cls, verdict_icon, verdict_text = (
                        "verdict-approve", "✅", "APPROVED"
                    )
                elif verdict == "REJECT":
                    verdict_cls, verdict_icon, verdict_text = (
                        "verdict-reject", "🚨", "REJECTED"
                    )
                else:
                    verdict_cls, verdict_icon, verdict_text = (
                        "verdict-review", "⚠️", "MANUAL REVIEW"
                    )

                st.markdown(
                    f'<div class="verdict-card {verdict_cls}">{verdict_icon} KYC {verdict_text}</div>',
                    unsafe_allow_html=True,
                )

            # ── Missing fields form (agent asks) ──────────────────────────────
            compiled = {**current_data, **enriched_data}
            # Also filter out already enriched
            enriched_field_names = [t["field"] for t in result.get("enrichment_tasks", []) if t.get("status") == "SUCCESS"]
            fields_still_needed = [f for f in need_user_input if compiled.get(f) is None or compiled.get(f) == ""]
            fields_still_needed = [f for f in fields_still_needed if f not in enriched_field_names]

            if fields_still_needed:
                agent_ask_msg = (
                    f"Almost done! I just need a few more details to complete your "
                    f"{purpose_title} verification. Please fill in the fields below:"
                )
                if agent_ask_msg not in st.session_state.kyc_chat and agent_ask_msg not in st.session_state.get("kyc_pending_messages", []):
                    st.session_state.kyc_pending_messages = [agent_ask_msg]
                    st.session_state.kyc_next_avatar = "idle"
                    st.rerun()

                st.markdown(
                    f'<div style="background:rgba(122,29,93,0.04); border:1px solid rgba(122,29,93,0.2); '
                    f'border-radius:12px; padding:16px 18px; margin:14px 0;">'
                    f'<p style="font-size:0.88rem; color:#4b5563; margin:0 0 10px 0;">'
                    f'To complete your <strong>{purpose_title}</strong> profile, '
                    f'I need the following details:</p></div>',
                    unsafe_allow_html=True,
                )

                with st.form("kyc_missing_fields_form"):
                    user_inputs = {}
                    for field in fields_still_needed:
                        label = field.replace("_", " ").title()
                        if "email" in field:
                            user_inputs[field] = st.text_input(label, placeholder="your@email.com", key=f"mf_{field}")
                        elif "phone" in field:
                            user_inputs[field] = st.text_input(label, placeholder="+91 XXXXX XXXXX", key=f"mf_{field}")
                        elif "wallet" in field:
                            user_inputs[field] = st.text_input(label, placeholder="0x...", key=f"mf_{field}")
                        elif any(x in field for x in ["income", "liabilities", "score", "emi"]):
                            user_inputs[field] = st.number_input(label, min_value=0, step=1000, key=f"mf_{field}")
                        elif "dob" in field:
                            user_inputs[field] = st.text_input(label, placeholder="YYYY-MM-DD", key=f"mf_{field}")
                        elif "type" in field or "status" in field:
                            options = {
                                "employment_type": ["salaried", "self_employed", "freelancer", "student", "retired", "unemployed"],
                                "business_type": ["private_limited", "sole_proprietor", "partnership", "llp"],
                            }.get(field, [])
                            if options:
                                user_inputs[field] = st.selectbox(label, options, key=f"mf_{field}")
                            else:
                                user_inputs[field] = st.text_input(label, key=f"mf_{field}")
                        else:
                            user_inputs[field] = st.text_input(label, placeholder=f"Enter {label.lower()}", key=f"mf_{field}")

                    submitted = st.form_submit_button("Submit & Complete Verification", use_container_width=True)

                    if submitted:
                        # Re-run enrichment with new data
                        from orchestrator import enrichment_node, risk_fusion_node, decision_node

                        new_current = {**compiled, **{k: v for k, v in user_inputs.items() if v is not None and v != ""}}
                        updated_state = {
                            **result,
                            "current_data": new_current,
                            "need_user_input": [],
                            "enriched_data": {},
                            "enrichment_tasks": [],
                        }

                        enrich_out = enrichment_node(updated_state)
                        updated_state.update(enrich_out)

                        # Check if any missing details are still needed
                        need_user_input_new = updated_state.get("need_user_input", [])
                        compiled_new = {**(updated_state.get("current_data") or {}), **(updated_state.get("enriched_data") or {})}
                        enriched_field_names_new = [t["field"] for t in updated_state.get("enrichment_tasks", []) if t.get("status") == "SUCCESS"]
                        fields_still_needed_new = [f for f in need_user_input_new if compiled_new.get(f) is None or compiled_new.get(f) == ""]
                        fields_still_needed_new = [f for f in fields_still_needed_new if f not in enriched_field_names_new]

                        if fields_still_needed_new:
                            updated_state["agent_paused"] = True
                            new_msgs = enrich_out.get("agent_messages", [])
                        else:
                            updated_state["agent_paused"] = False

                            fusion_out = risk_fusion_node(updated_state)
                            updated_state.update(fusion_out)

                            decision_out = decision_node(updated_state)
                            updated_state.update(decision_out)

                            # Persist KYC details in Neo4j
                            try:
                                from neo4j_integration import save_kyc_to_neo4j
                                save_kyc_to_neo4j(updated_state)
                            except Exception as e:
                                print(f"Failed to save to Neo4j: {e}")

                            # Merge new messages
                            new_msgs = (
                                enrich_out.get("agent_messages", [])
                                + fusion_out.get("agent_messages", [])
                                + decision_out.get("agent_messages", [])
                            )

                        # Deduplicate
                        existing = set(st.session_state.kyc_chat)
                        unique_new_msgs = [m for m in new_msgs if m not in existing]

                        st.session_state.kyc_orchestrator_result = updated_state
                        st.session_state.kyc_pending_messages = unique_new_msgs
                        st.session_state.kyc_next_avatar = "idle"
                        st.rerun()

            else:
                # All complete!
                final_msg = (
                    f"✅ Your KYC profile for **{purpose_title}** is fully complete and verified. "
                    f"All required attributes have been resolved. Thank you!"
                )
                if final_msg not in st.session_state.kyc_chat and final_msg not in st.session_state.get("kyc_pending_messages", []):
                    st.session_state.kyc_pending_messages = [final_msg]
                    st.session_state.kyc_next_avatar = "idle"
                    st.rerun()

                st.markdown(
                    '<div style="text-align:center; padding:20px 0;">'
                    '<div style="font-size:3rem; margin-bottom:10px;">🎉</div>'
                    '<p style="color:#374151; font-size:0.95rem;">Your verification is complete!</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.balloons()

                if st.button("Start New KYC Verification", use_container_width=True):
                    reset_kyc_state(domain, purpose_title)
                    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# HOME PAGE
# ─────────────────────────────────────────────────────────────────────────────

def home_page():
    st.markdown(
        """
        <div style="text-align:center; margin:50px auto 40px auto; max-width:600px;">
            <div style="font-size:3.5rem; margin-bottom:14px;">🛡️</div>
            <h1 style="color:#7A1D5D; font-weight:800; font-size:2.2rem; margin:0 0 12px 0;">
                KYC Compliance Portal
            </h1>
            <p style="color:#6b7280; font-size:1rem; line-height:1.6; margin:0;">
                Intelligent, agentic identity verification powered by LangGraph.<br>
                Select a verification channel to begin.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Cards
    domains = [
        ("personal_loan",      "🏦", "Bank Loan Verification",       "Identity + financial compliance checks for personal and commercial loan processing.", bank_loan_pg),
        ("bank_account",       "💳", "Bank Account Opening",         "Register personal bank accounts with full identity compliance checks.",              bank_account_pg),
        ("amazon_seller",      "📦", "Amazon Seller Onboarding",     "Screen business entities and verify identities for merchant accounts.",              amazon_seller_pg),
        ("vendor_onboarding",  "🏭", "Vendor Compliance Onboarding", "Audit vendor certificates and corporate status for vendor registries.",              vendor_pg),
        ("insurance",          "☂️", "Insurance Policy Onboarding",  "Verify policyholder claims and validate identity for insurance policies.",           insurance_pg),
        ("crypto_exchange",    "🪙", "Crypto Exchange Registration",  "KYC/AML identity audits for cryptocurrency wallets and traders.",                   crypto_pg),
    ]

    cols = st.columns(2, gap="large")
    for i, (domain, icon, title, desc, page) in enumerate(domains):
        col = cols[i % 2]
        doc_info = DOMAIN_DOC_REQUIREMENTS.get(domain, {})
        all_doc_keys = doc_info.get("primary", []) + doc_info.get("additional", [])
        doc_tags = " · ".join(
            DOC_TYPE_META.get(k, {}).get("label", k) for k in all_doc_keys[:3]
        )

        with col:
            st.markdown(
                f"""
                <div style="background:#fff; border-radius:16px; padding:22px 24px; margin-bottom:20px;
                            border:1px solid #e8ecf0; box-shadow:0 4px 16px rgba(0,0,0,0.05);
                            transition:all 0.25s ease;"
                     onmouseover="this.style.boxShadow='0 8px 28px rgba(122,29,93,0.12)'; this.style.borderColor='#c4b5d0';"
                     onmouseout="this.style.boxShadow='0 4px 16px rgba(0,0,0,0.05)'; this.style.borderColor='#e8ecf0';">
                    <div style="font-size:1.8rem; margin-bottom:8px;">{icon}</div>
                    <h3 style="color:#7A1D5D; font-weight:700; font-size:1.1rem; margin:0 0 6px 0;">{title}</h3>
                    <p style="color:#6b7280; font-size:0.85rem; margin:0 0 12px 0; line-height:1.5;">{desc}</p>
                    <div style="font-size:0.72rem; color:#9ca3af; font-weight:600; margin-bottom:14px;">
                        Requires: {doc_tags}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Launch {title}", key=f"btn_{domain}", use_container_width=True):
                st.switch_page(page)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE RUNNERS
# ─────────────────────────────────────────────────────────────────────────────

def run_bank_loan():
    kyc_verification_page("personal_loan", "🏦 Bank Loan Verification")

def run_bank_account():
    kyc_verification_page("bank_account", "💳 Bank Account Opening")

def run_amazon_seller():
    kyc_verification_page("amazon_seller", "📦 Amazon Seller Onboarding")

def run_vendor():
    kyc_verification_page("vendor_onboarding", "🏭 Vendor Onboarding Compliance")

def run_insurance():
    kyc_verification_page("insurance", "☂️ Insurance Policy Onboarding")

def run_crypto():
    kyc_verification_page("crypto_exchange", "🪙 Crypto Exchange Registration")


# ─────────────────────────────────────────────────────────────────────────────
# NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────

home_pg          = st.Page(home_page,         title="Home Portal",             url_path="",              default=True)
bank_loan_pg     = st.Page(run_bank_loan,     title="Bank Loan Verification",  url_path="bank-loan")
bank_account_pg  = st.Page(run_bank_account,  title="Bank Account Opening",    url_path="bank-account")
amazon_seller_pg = st.Page(run_amazon_seller, title="Amazon Seller Onboarding",url_path="amazon-seller")
vendor_pg        = st.Page(run_vendor,        title="Vendor Compliance",        url_path="vendor")
insurance_pg     = st.Page(run_insurance,     title="Insurance Policy",         url_path="insurance")
crypto_pg        = st.Page(run_crypto,        title="Crypto Exchange",          url_path="crypto")

pages = [home_pg, bank_loan_pg, bank_account_pg, amazon_seller_pg, vendor_pg, insurance_pg, crypto_pg]

pg = st.navigation(pages, position="hidden")
pg.run()
