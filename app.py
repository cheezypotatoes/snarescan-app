"""SnareScan: Streamlit app for the fine-tuned DistilBERT phishing email classifier.

The model loads from a local ./snarescan_model folder if there is one, otherwise from the
Hugging Face Hub repo "jorgeMac1223/snarescan-distilbert".
Set SNARESCAN_MODEL (environment variable or Streamlit secret) to use a different folder or repo.
For a private Hub repo, also set HF_TOKEN.
"""
import html
import io
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from generator import make_email
from predictor import SnareScanModel

APP_DIR = Path(__file__).resolve().parent
DEFAULT_LOCAL_MODEL = APP_DIR / "snarescan_model"
HUB_MODELS = ["jorgeMac1223/snarescan-distilbert-v2", "jorgeMac1223/snarescan-distilbert"]  # tried in order
APP_VERSION = "3"  # bump to force a fresh model load after code changes
MAX_LENGTH = 512
TOP_FOCUS = 5

st.set_page_config(page_title="SnareScan · Phishing detector", page_icon="🎣", layout="wide")

# ---------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --bg: #0a0d14; --panel: #121722; --panel-2: #171d2b; --line: rgba(255,255,255,0.08);
  --text: #e7eaf0; --muted: #8b93a7; --red: #ff4d5e; --red-soft: rgba(255,77,94,0.14);
  --amber: #ffb547; --green: #34d399; --accent: #7c8cff;
}
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, rgba(124,140,255,0.10), transparent 60%),
                     radial-gradient(900px 500px at 100% 0%, rgba(255,77,94,0.08), transparent 60%), var(--bg);
         color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--line); }
.block-container { padding-top: 2rem; max-width: 1250px; }

/* hero */
.hero { display:flex; align-items:center; gap:16px; margin-bottom: 0.4rem; }
.hero-logo { width:52px; height:52px; border-radius:14px; display:grid; place-items:center; font-size:28px;
             background: linear-gradient(135deg, #ff4d5e, #7c8cff); box-shadow: 0 8px 30px rgba(255,77,94,0.25); }
.hero h1 { margin:0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;
           background: linear-gradient(90deg, #fff, #b9c0d4); -webkit-background-clip: text; color: transparent; }
.hero p { margin: 2px 0 0; color: var(--muted); }
.chip { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight:600;
        border:1px solid var(--line); background: var(--panel-2); color: var(--muted); margin-right:6px; }

/* cards */
.card { background: linear-gradient(180deg, var(--panel-2), var(--panel)); border:1px solid var(--line);
        border-radius: 18px; padding: 20px 22px; margin-bottom: 16px; }
.card h3 { margin: 0 0 4px; font-size: 1.05rem; font-weight: 700; }
.card .sub { color: var(--muted); font-size: 0.85rem; margin-bottom: 12px; }

/* verdict */
.verdict { border-radius: 18px; padding: 22px; margin-bottom: 16px; border:1px solid var(--line); }
.verdict .label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; opacity:.85; }
.verdict .title { font-size: 1.7rem; font-weight: 800; margin: 4px 0 10px; letter-spacing: -0.01em; }
.meter { height: 10px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
.meter > div { height: 100%; border-radius: 999px; }
.verdict .row { display:flex; justify-content:space-between; color: var(--muted); font-size: 0.8rem; margin-top: 8px; }
.v-high { background: linear-gradient(135deg, rgba(255,77,94,0.22), rgba(255,77,94,0.06)); border-color: rgba(255,77,94,0.35); }
.v-mid  { background: linear-gradient(135deg, rgba(255,181,71,0.20), rgba(255,181,71,0.05)); border-color: rgba(255,181,71,0.35); }
.v-low  { background: linear-gradient(135deg, rgba(52,211,153,0.18), rgba(52,211,153,0.05)); border-color: rgba(52,211,153,0.30); }

/* focus view */
.email-view { line-height: 2.0; font-size: 0.95rem; color: #cfd4e0; background: #0d111a; border: 1px solid var(--line);
              border-radius: 14px; padding: 16px 18px; max-height: 360px; overflow-y: auto; white-space: normal; }
.fw { padding: 2px 4px; border-radius: 6px; color: #fff; }
.badge { display:inline-grid; place-items:center; min-width: 18px; height: 18px; border-radius: 999px; font-size: 0.68rem;
         font-weight: 800; background: var(--red); color: #fff; margin-right: 3px; vertical-align: 2px;
         box-shadow: 0 0 0 3px rgba(255,77,94,0.25); }
.focus-item { display:flex; gap: 12px; align-items:flex-start; padding: 10px 12px; border-radius: 12px;
              border: 1px solid var(--line); background: rgba(255,255,255,0.02); margin-bottom: 8px; text-decoration:none; }
a.focus-item, a.focus-item * { text-decoration: none !important; color: inherit; }
.focus-item:hover { border-color: rgba(255,77,94,0.45); background: var(--red-soft); }
.badge.g, .focus-item .n.g { background: #10b981; box-shadow: 0 0 0 3px rgba(16,185,129,0.25); }
.strength { font-size:0.72rem; font-weight:700; padding:1px 8px; border-radius:999px; border:1px solid var(--line); color: var(--muted); }
.focus-item .n { flex: none; width: 26px; height: 26px; border-radius: 8px; display:grid; place-items:center;
                 background: var(--red); color: #fff; font-weight: 800; font-size: 0.8rem; }
.focus-item .w { font-weight: 700; color: #fff !important; }
.focus-item .ctx { color: var(--muted) !important; font-size: 0.82rem; margin-top: 2px; }
.focus-item .ctx b { color: #ffd0d5; }
.bar { height: 6px; border-radius: 999px; background: rgba(255,255,255,0.07); margin-top: 6px; }
.bar > div { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #ff4d5e, #ff8a7a); }
.bar.g > div { background: linear-gradient(90deg, #10b981, #6ee7b7); }
.share { margin-left:auto; color:#ffb3bb !important; font-weight:700; font-size:0.85rem; white-space:nowrap; }
.legend { display:flex; gap:14px; align-items:center; color: var(--muted); font-size: 0.8rem; margin: 8px 0 2px; }
.legend .sw { display:inline-block; width: 14px; height: 14px; border-radius: 4px; vertical-align: middle; }

/* sign list */
.sign { padding: 8px 12px; border-radius: 10px; border:1px solid var(--line); margin-bottom: 6px; font-size: 0.88rem; }
.sign b { color: #fff; }

/* widgets */
.stTextInput input, .stTextArea textarea { background: #0d111a !important; border-radius: 12px !important;
    border: 1px solid var(--line) !important; color: var(--text) !important; }
.stButton > button { border-radius: 12px; border: 1px solid var(--line); background: var(--panel-2); color: var(--text);
                     font-weight: 600; transition: all .15s ease; }
.stButton > button:hover { border-color: rgba(124,140,255,0.6); color: #fff; transform: translateY(-1px); }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #ff4d5e, #e8364b); border: none; color: #fff;
                                     box-shadow: 0 8px 24px rgba(255,77,94,0.30); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: var(--panel); padding: 6px; border-radius: 14px; border:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 8px 16px; height: auto; }
.stTabs [aria-selected="true"] { background: var(--panel-2); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
[data-testid="stMetric"] { background: var(--panel); border:1px solid var(--line); border-radius: 14px; padding: 12px 14px; }
.footer { color: var(--muted); font-size: 0.78rem; text-align:center; margin-top: 30px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- configuration
def get_setting(name, default=None):
    """Read a setting from the environment first, then from Streamlit secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets.toml file
        return default


_setting = get_setting("SNARESCAN_MODEL")
if _setting:
    MODEL_SOURCES = (_setting,)
elif DEFAULT_LOCAL_MODEL.is_dir():
    MODEL_SOURCES = (str(DEFAULT_LOCAL_MODEL),)
else:
    MODEL_SOURCES = tuple(HUB_MODELS)
HF_TOKEN = get_setting("HF_TOKEN")


@st.cache_resource(show_spinner="Loading the SnareScan model (first start can take ~30 s)…")
def load_model(sources, token, app_version):
    """Load the first source that works (v2 first, then v1). Returns (model, source)."""
    errors = []
    for src in sources:
        try:
            return SnareScanModel.load(src, token=token, max_length=MAX_LENGTH), src
        except Exception as exc:  # e.g. v2 not uploaded yet
            errors.append(f"{src}: {type(exc).__name__}: {exc}")
    raise RuntimeError("\n".join(errors))


join_email = SnareScanModel.join_email


# ---------------------------------------------------------------- display helpers
def fmt_score(p):
    """The model's probabilities are overconfident, so never show a fake-precise 100.0% / 0.0%."""
    if p >= 0.99:
        return "99%+"
    if p <= 0.01:
        return "<1%"
    return f"{p:.0%}"


def verdict_html(p, threshold):
    if p >= max(threshold, 0.9):
        cls, label, title, color = "v-high", "High risk", "⚠️ Likely phishing", "#ff4d5e"
    elif p >= threshold:
        cls, label, title, color = "v-mid", "Suspicious", "⚠️ Possibly phishing", "#ffb547"
    elif p >= 0.1:
        cls, label, title, color = "v-mid", "Uncertain", "🤔 Probably legitimate", "#ffb547"
    else:
        cls, label, title, color = "v-low", "Low risk", "✅ Likely legitimate", "#34d399"
    width = max(3, min(100, p * 100))
    return f"""
    <div class="verdict {cls}">
      <div class="label" style="color:{color}">{label}</div>
      <div class="title">{title}</div>
      <div class="meter"><div style="width:{width:.0f}%;background:{color}"></div></div>
      <div class="row"><span>Phishing score: <b style="color:#fff">{fmt_score(p)}</b></span>
                       <span>flag at ≥ {threshold:.0%}</span></div>
    </div>"""


MIN_EFFECT, STRONG_EFFECT = 0.15, 1.0   # in logit units; smaller effects are not highlighted


def strength(v):
    v = abs(v)
    return "Strong" if v >= STRONG_EFFECT else ("Moderate" if v >= 0.4 else "Weak")


def focus_html(base_margin, pairs, is_phish, top_n=TOP_FOCUS):
    """Email with highlights (red = toward phishing, green = toward legitimate), numbered badges on the words that
    most supported the verdict, and a list showing how the score changes without each word."""
    direction = 1.0 if is_phish else -1.0
    support = [v * direction for _, v in pairs]                    # > 0 means the word supports the verdict
    top = sorted([i for i, v in enumerate(support) if v >= MIN_EFFECT], key=lambda i: support[i], reverse=True)[:top_n]
    rank_of = {i: r + 1 for r, i in enumerate(top)}
    g = "" if is_phish else " g"

    spans = []
    for i, (word, v) in enumerate(pairs):
        w = html.escape(word)
        if abs(v) < MIN_EFFECT:
            spans.append(w); continue
        a = min(1.0, abs(v) / 2.0)
        bg = f"rgba(255,77,94,{0.18 + 0.62 * a:.2f})" if v > 0 else f"rgba(16,185,129,{0.18 + 0.55 * a:.2f})"
        word_html = f'<span class="fw" title="{strength(v)} push toward {"phishing" if v > 0 else "legitimate"}" style="background:{bg}">{w}</span>'
        if i in rank_of:
            word_html = f'<span id="focus-{rank_of[i]}"><span class="badge{g}">{rank_of[i]}</span>{word_html}</span>'
        spans.append(word_html)
    email = '<div class="email-view">' + " ".join(spans) + "</div>"

    words = [w for w, _ in pairs]
    p_now = model.margin_to_proba(base_margin)
    def item(r, i, cls):
        v = pairs[i][1]
        lo, hi = max(0, i - 6), min(len(words), i + 7)
        ctx = " ".join(html.escape(x) for x in words[lo:i]) + f" <b>{html.escape(words[i])}</b> " + \
              " ".join(html.escape(x) for x in words[i + 1:hi])
        ctx = ("… " if lo > 0 else "") + ctx + (" …" if hi < len(words) else "")
        p_without = model.margin_to_proba(base_margin - v)
        return f"""
        <a class="focus-item" href="#focus-{r}">
          <div class="n{cls}">{r}</div>
          <div style="flex:1;min-width:0">
            <div style="display:flex;align-items:center;gap:8px"><span class="w">{html.escape(words[i])}</span>
                 <span class="strength">{strength(v)}</span></div>
            <div class="share" style="margin:2px 0 0">Score without this word: {fmt_score(p_now)} → {fmt_score(p_without)}</div>
            <div class="ctx">{ctx}</div>
            <div class="bar{cls}"><div style="width:{max(4, min(100, abs(v) / 3.0 * 100)):.0f}%"></div></div>
          </div>
        </a>"""
    items = "".join(item(r, i, g) for r, i in enumerate(top, start=1))
    other = sorted([i for i, v in enumerate(support) if v <= -MIN_EFFECT], key=lambda i: support[i])[:top_n]
    other_items = [(words[i], strength(pairs[i][1])) for i in other]
    return email, items, other_items


# ---------------------------------------------------------------- warning signs
# Simple rules shown NEXT TO the model's answer. They are not used by the model; they give the
# user concrete things to check and show when the model and common phishing signs disagree.
URL_RE = re.compile(r"(https?://[^\s<>\"')\]]+|www\.[^\s<>\"')\]]+)", re.I)
RULES = [
    ("Urgency or threats",
     r"\burgent\b|\bimmediate(ly)?\b|within \d+ ?(hours|hrs|days)|\bsuspend(ed|sion)?\b|\blocked\b|"
     r"final (notice|warning)|act now|\bexpire[sd]?\b|right away|as soon as possible"),
    ("Asks for passwords, codes or payment details",
     r"\bpassword\b|\bpasscode\b|\bOTP\b|one[- ]time (code|pin)|\bPIN\b|card (details|number)|\bCVV\b|"
     r"bank (account (number|details)|details)|routing number|social security|\bSSN\b|login details|credentials"),
    ("Asks you to verify or confirm your account",
     r"verify your|confirm your (identity|account|details|information)|update your (account|payment|billing)|"
     r"validate your|re-?activate"),
    ("Money request or prize",
     r"wire transfer|gift ?cards?|\bbitcoin\b|\bcrypto\b|you (have )?won|\bprize\b|\blottery\b|refund|"
     r"\binvoice\b.*\b(overdue|unpaid)\b|unpaid invoice|payment (failed|declined)"),
    ("Generic greeting",
     r"\bdear (customer|user|member|client|account holder|valued customer|sir/madam|employee)\b"),
    ("Placeholder text (common in AI-generated phishing)", r"<<[^<>]*>>|\[[A-Z][^\[\]]{1,40}\]"),
]


def link_warnings(text):
    notes = []
    for url in URL_RE.findall(text):
        full = url if url.lower().startswith("http") else "http://" + url
        host = (urlparse(full).hostname or "").lower()
        if not host:
            continue
        if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
            notes.append(f"Link goes to a bare IP address: `{host}`")
        elif full.lower().startswith("http://"):
            notes.append(f"Link is not HTTPS: `{host}`")
        if host.count("-") >= 2:
            notes.append(f"Domain has many hyphens (often a look-alike): `{host}`")
        if any(w in host for w in ("secure", "verify", "login", "account", "update", "support")) and host.count(".") >= 1:
            notes.append(f"Domain uses words like *secure/verify/login*: `{host}`")
        if re.search(r"\.(xyz|top|click|zip|ru|tk|ml|ga|cf|gq)$", host):
            notes.append(f"Uncommon top-level domain: `{host}`")
    return list(dict.fromkeys(notes))  # unique, keep order


def warning_signs(text):
    found = []
    for name, pattern in RULES:
        hits = sorted({m.group(0) for m in re.finditer(pattern, text, re.I)}, key=str.lower)
        if hits:
            found.append((name, hits[:5]))
    return found, link_warnings(text)


# ---------------------------------------------------------------- load
try:
    model, MODEL_SOURCE = load_model(MODEL_SOURCES, HF_TOKEN, APP_VERSION)
    info, device = model.info, model.device
    IS_LOCAL = Path(MODEL_SOURCE).is_dir()
except Exception as exc:
    st.title("🎣 SnareScan")
    st.error(
        f"Could not load the model from **{', '.join(MODEL_SOURCES)}**.\n\n"
        "- Running locally: put the `snarescan_model` folder next to `app.py`.\n"
        "- Using Hugging Face Hub: set `SNARESCAN_MODEL` to your repo id in the app's Secrets, "
        "and `HF_TOKEN` if the repo is private."
    )
    with st.expander("Error details"):
        st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    options = {"Default (50%)": 0.5}
    if "dev_threshold" in info:
        options[f"Validation-tuned ({info['dev_threshold']:.0%})"] = float(info["dev_threshold"])
    choice = st.radio("Flag as phishing when score ≥", list(options), index=0)
    threshold = options[choice]
    show_focus = st.toggle("Show what the model focused on", value=True)
    show_signs = st.toggle("Show rule-based checklist", value=True)
    st.divider()
    st.markdown("### 🧠 Model")
    st.caption(f"**{info.get('base_model', 'distilbert-base-uncased')}** fine-tuned on "
               f"{info.get('training_data', 'Enron-v2 + E-PhishLLM')}")
    st.caption(f"Version **{info.get('version', 'v1')}** · loaded from {'local folder' if IS_LOCAL else 'Hugging Face Hub'} "
               f"· running on {device.upper()}")
    if model.temperature != 1.0:
        st.caption(f"Scores calibrated with temperature {model.temperature:.2f}.")

# ---------------------------------------------------------------- hero
st.markdown("""
<div class="hero">
  <div class="hero-logo">🎣</div>
  <div><h1>SnareScan</h1>
       <p>AI phishing email detector · DistilBERT fine-tuned on Enron-v2 + E-PhishLLM</p></div>
</div>
<div style="margin:6px 0 18px">
  <span class="chip">🔍 Explains its decision</span><span class="chip">📄 Batch CSV</span><span class="chip">🌙 Runs on CPU</span>
</div>""", unsafe_allow_html=True)

tab_single, tab_batch, tab_about = st.tabs(["📧  Scan an email", "📄  Scan a CSV", "📊  About the model"])

# ---------------------------------------------------------------- single email
with tab_single:
    st.caption("GENERATE A TEST EMAIL · new every click, never in the model's training data")
    g_style, g1, g2, g3 = st.columns([1.3, 1, 1, 1])
    style = g_style.radio("Style", ["Subtle", "Obvious"], horizontal=True, label_visibility="collapsed",
                          help="Obvious: classic phishing signs (urgency, threats, password requests). "
                               "Subtle: calm, realistic wording that the model has not seen in training.")
    clicked = None
    if g1.button("🎣 Random phishing", use_container_width=True):
        clicked = "phishing"
    if g2.button("✅ Random legitimate", use_container_width=True):
        clicked = "legitimate"
    if g3.button("🎲 Surprise me", use_container_width=True, help="Random type; the answer is revealed after you scan."):
        clicked = "surprise"
    if clicked:
        e = make_email(clicked, style.lower())
        st.session_state["subject"], st.session_state["body"] = e["subject"], e["body"]
        st.session_state["truth"] = {"label": e["label"], "scenario": e["scenario"], "hidden": clicked == "surprise",
                                     "text": join_email(e["subject"], e["body"]), "style": style}
        st.session_state.pop("result", None)
    truth = st.session_state.get("truth")
    if truth and not truth["hidden"]:
        st.caption(f"Generated: **{'phishing' if truth['label'] else 'legitimate'}** · {truth['scenario']} · {truth['style'].lower()} style")
    elif truth:
        st.caption("Generated: **mystery email** – scan it to reveal the answer.")

    left, right = st.columns([5, 4], gap="large")
    with left:
        subject = st.text_input("Subject", key="subject", placeholder="e.g. Your account will be suspended")
        body = st.text_area("Body", key="body", height=280, placeholder="Paste the email text here…")
        if st.button("Scan email", type="primary", use_container_width=True):
            text = join_email(subject, body)
            if not text:
                st.warning("Enter a subject or body first.")
            else:
                with st.spinner("Scanning…"):
                    t = st.session_state.get("truth")
                    st.session_state["result"] = {
                        "truth": t if t and t["text"] == text else None,   # only if the generated email wasn't edited
                        "text": text,
                        "prob": model.predict_proba([text])[0],
                        "explain": model.explain(text) if show_focus else None,
                        "tokens": model.n_tokens(text),
                    }
                    r = st.session_state["result"]
                    if r["truth"]:
                        board = st.session_state.setdefault("board", {"right": 0, "total": 0})
                        board["total"] += 1
                        board["right"] += int((r["prob"] >= threshold) == bool(r["truth"]["label"]))

    with right:
        res = st.session_state.get("result")
        if not res:
            st.markdown('<div class="card"><h3>Ready when you are</h3>'
                        '<div class="sub">Generate a test email above or paste your own, then press <b>Scan email</b>. '
                        'You will see the verdict, the words the model focused on, and a rule-based checklist.</div></div>',
                        unsafe_allow_html=True)
        else:
            p = res["prob"]
            st.markdown(verdict_html(p, threshold), unsafe_allow_html=True)
            t = res.get("truth")
            if t:
                right = (p >= threshold) == bool(t["label"])
                actual = "phishing" if t["label"] else "legitimate"
                board = st.session_state.get("board", {"right": 0, "total": 0})
                color = "#34d399" if right else "#ff4d5e"
                st.markdown(f'<div class="card" style="border-color:{color}55"><h3>{"✓ The model got it right" if right else "✗ The model got it wrong"}</h3>'
                            f'<div class="sub" style="margin:0">This generated email is <b style="color:{color}">{actual}</b> '
                            f'({html.escape(t["scenario"])}, {t["style"].lower()} style).<br>'
                            f'Model score on generated emails this session: <b>{board["right"]}/{board["total"]}</b></div></div>',
                            unsafe_allow_html=True)
            st.caption("The score is the model's confidence, not a guarantee. Fine-tuned models like this one are "
                       "often overconfident, so scores near 0% or 100% are shown as “<1%” or “99%+”.")
            if res["tokens"] > MAX_LENGTH:
                st.caption(f"This email has {res['tokens']} tokens; the model read only the first {MAX_LENGTH}.")

            if show_signs:
                signs, links = warning_signs(res["text"])
                rows = [f'<div class="sign"><b>{n}:</b> ' + ", ".join(f"“{html.escape(h)}”" for h in hits) + "</div>"
                        for n, hits in signs] + [f'<div class="sign">{html.escape(x).replace("`", "")}</div>' for x in links]
                st.markdown('<div class="card"><h3>🧾 Rule-based checklist</h3>'
                            '<div class="sub">Fixed rules written by us, <b>not</b> the model. '
                            'Compare them with what the model focused on.</div>'
                            + ("".join(rows) or '<div class="sub">No common warning signs found.</div>') + "</div>",
                            unsafe_allow_html=True)
                n_signs = len(signs) + len(links)
                if p < threshold and links:
                    st.warning("⚠️ The model says legitimate, but a link in this email looks suspicious "
                               "(see the checklist). Don't click it; check the sender through an official channel.")
                elif p < threshold and n_signs >= 3:
                    st.warning("The model says legitimate, but this email has several common phishing signs. "
                               "Verify it through an official channel.")

    # ----- focus view (full width under the inputs)
    res = st.session_state.get("result")
    if res and show_focus and res.get("explain") is not None:
        base_margin, pairs = res["explain"]
        is_phish = res["prob"] >= threshold
        email, items, other = focus_html(base_margin, pairs, is_phish)
        verdict_word = "phishing" if is_phish else "legitimate"
        st.markdown(f'<div class="card" style="margin-top:8px"><h3>🔍 What the model focused on</h3>'
                    '<div class="sub">Measured on the model itself: each word was removed one at a time and the email '
                    're-scored. Numbers mark the words that most supported the verdict '
                    f'(<b>{verdict_word}</b>); the list shows how the score changes without each one. '
                    'Words with only a tiny effect are not highlighted.</div>'
                    '<div class="legend"><span><span class="sw" style="background:rgba(255,77,94,0.75)"></span> pushed toward phishing</span>'
                    '<span><span class="sw" style="background:rgba(16,185,129,0.7)"></span> pushed toward legitimate</span></div></div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.markdown(email, unsafe_allow_html=True)
            if len(res["text"].split()) > 200:
                st.caption("Only the first 200 words were checked.")
        with c2:
            if items:
                st.markdown(f"**Top words behind “{verdict_word}”**")
                st.markdown(items, unsafe_allow_html=True)
            else:
                st.info("No single word has a strong effect. The decision comes from the email as a whole "
                        "(its overall wording and style).")
            if other:
                st.markdown(f"**Signals pointing the other way:** " +
                            ", ".join(f"`{w}` ({s_.lower()})" for w, s_ in other))
            elif not is_phish:
                st.caption("No word pushed noticeably toward phishing.")
    elif res and show_focus:
        st.caption("Press **Scan email** again to see what the model focused on.")

# ---------------------------------------------------------------- batch CSV
with tab_batch:
    st.markdown('<div class="card"><h3>Scan many emails at once</h3><div class="sub">Upload a CSV with a '
                '<b>text</b> column, or <b>subject</b> and <b>body</b> columns. Add a <b>label</b> column '
                '(0 = legitimate, 1 = phishing) to see accuracy, F1 and a confusion matrix.</div></div>',
                unsafe_allow_html=True)
    upload = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    if upload is not None:
        df = pd.read_csv(upload)
        lower = {c.lower(): c for c in df.columns}
        if "text" in lower:
            texts = df[lower["text"]].fillna("").astype(str).tolist()
        elif "subject" in lower and "body" in lower:
            texts = [join_email(s, b) for s, b in zip(df[lower["subject"]].fillna(""), df[lower["body"]].fillna(""))]
        else:
            st.error("The CSV needs a 'text' column, or both 'subject' and 'body' columns.")
            st.stop()

        progress = st.progress(0.0, text=f"Scanning {len(texts):,} emails…")
        probs, step = [], 64
        for i in range(0, len(texts), step):
            probs += model.predict_proba(texts[i:i + step])
            progress.progress(min(1.0, (i + step) / max(1, len(texts))), text=f"Scanned {len(probs):,} / {len(texts):,}")
        progress.empty()

        df["phishing_score"] = [fmt_score(p) for p in probs]
        df["prediction"] = ["phishing" if p >= threshold else "legitimate" for p in probs]
        c1, c2 = st.columns(2)
        c1.metric("Emails", f"{len(df):,}")
        c2.metric("Flagged as phishing", f"{(df['prediction'] == 'phishing').sum():,}")

        if "label" in lower:
            from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
            y = pd.to_numeric(df[lower["label"]], errors="coerce")
            ok = y.isin([0, 1])
            yt, yp = y[ok].astype(int), (df.loc[ok, "prediction"] == "phishing").astype(int)
            m = st.columns(4)
            m[0].metric("Accuracy", f"{accuracy_score(yt, yp):.1%}")
            m[1].metric("Phishing F1", f"{f1_score(yt, yp, zero_division=0):.3f}")
            m[2].metric("Precision", f"{precision_score(yt, yp, zero_division=0):.3f}")
            m[3].metric("Recall", f"{recall_score(yt, yp, zero_division=0):.3f}")
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            st.dataframe(pd.DataFrame(cm, index=["actual legitimate", "actual phishing"],
                                      columns=["predicted legitimate", "predicted phishing"]))

        st.dataframe(df, use_container_width=True)
        buf = io.StringIO()
        df.assign(phishing_probability=[round(p, 4) for p in probs]).to_csv(buf, index=False)
        st.download_button("Download results CSV", buf.getvalue(), "snarescan_predictions.csv", "text/csv")

# ---------------------------------------------------------------- about
with tab_about:
    test = info.get("test_at_0.5")
    if test:
        st.markdown(f'<div class="card"><h3>Held-out test results</h3><div class="sub">This saved model on '
                    f'{info.get("test_n", 3451):,} E-PhishLLM emails it never saw during training (threshold 50%).</div></div>',
                    unsafe_allow_html=True)
        m = st.columns(5)
        m[0].metric("Accuracy", f"{test['accuracy']:.1%}")
        m[1].metric("Phishing F1", f"{test['f1_binary_phishing']:.3f}")
        m[2].metric("Precision", f"{test['precision_phishing']:.3f}")
        m[3].metric("Recall", f"{test['recall_phishing']:.3f}")
        if "auroc" in test:
            m[4].metric("AUROC", f"{test['auroc']:.3f}")
        if "confusion_matrix" in test:
            st.dataframe(pd.DataFrame(test["confusion_matrix"], index=["actual legitimate", "actual phishing"],
                                      columns=["predicted legitimate", "predicted phishing"]))
        orig, tricky_s = info.get("test_original_at_0.5"), info.get("tricky_at_0.5")
        if orig or tricky_s:
            st.markdown('<div class="card"><h3>Harder checks</h3><div class="sub">Original test split (with the '
                        '<code>&lt;&lt;link&gt;&gt;</code> placeholders) and a hand-written set of '
                        f'{info.get("tricky_n", 32)} tricky emails: subtle phishing and legitimate emails that use '
                        'phishing words. The tricky set is small, so treat it as a sanity check.</div></div>',
                        unsafe_allow_html=True)
            m = st.columns(4)
            if orig:
                m[0].metric("Original test F1", f"{orig['f1_binary_phishing']:.3f}")
            if tricky_s:
                m[1].metric("Tricky set accuracy", f"{tricky_s['accuracy']:.0%}")
                m[2].metric("Tricky phishing caught", f"{tricky_s['recall_phishing']:.0%}")
                m[3].metric("Tricky false alarms", f"{tricky_s['false_positive_rate']:.0%}")
    else:
        st.info("No model_info.json was found, so test scores can't be shown.")

    st.markdown("""
<div class="card"><h3>What these numbers do and don't mean</h3>
<div class="sub" style="margin:0">
<p>✅ <b>Not overfitting.</b> The test emails were never used in training, and validation and test scores match.</p>
<p>⚠️ <b>In-domain only.</b> Training and test emails come from the same AI generator (E-PhishLLM). The classes differ in easy
ways: phishing emails are shorter, often say “Dear User”, and many contain <code>&lt;&lt;link&gt;&gt;</code> placeholders.
A simple TF-IDF model also reaches about 99%.</p>
<p>📉 <b>New sources are harder.</b> Our earlier Enron-only model scored only 0.54 F1 on E-PhishLLM, so expect lower
accuracy on real phishing from other sources.</p>
<p>🎯 <b>Overconfident scores.</b> Fine-tuned models push scores toward 0% or 100%. Version 2 is calibrated with
temperature scaling on the validation split, but treat the score as a confidence level, not an exact chance.</p>
<p>🔧 <b>Version 2.</b> Retrained after we found shortcut learning: the <code>&lt;&lt;link&gt;&gt;</code> placeholders were
replaced with realistic look-alike links and normal links were added to legitimate emails, so the model has to judge
the link and wording instead of the generator's style.</p>
<p style="margin-bottom:0">🛡️ <b>Use it as a second opinion.</b> Always verify suspicious emails through official channels.</p>
</div></div>""", unsafe_allow_html=True)

st.markdown('<div class="footer">SnareScan · student research demo · predictions can be wrong</div>',
            unsafe_allow_html=True)
