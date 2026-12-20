"""SnareScan: Streamlit app for the fine-tuned DistilBERT phishing email classifier.

The model can come from two places:
  1. A local folder (default: ./snarescan_model next to this file), or
  2. The Hugging Face Hub repo "jorgeMac1223/snarescan-distilbert" (used when no local folder exists).

Set SNARESCAN_MODEL (environment variable or Streamlit secret) to a folder path or a Hub repo id.
For a private Hub repo, also set HF_TOKEN.
"""
import io
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from predictor import SnareScanModel

APP_DIR = Path(__file__).resolve().parent
DEFAULT_LOCAL_MODEL = APP_DIR / "snarescan_model"
DEFAULT_HUB_MODEL = "jorgeMac1223/snarescan-distilbert"
MAX_LENGTH = 512

st.set_page_config(page_title="SnareScan", page_icon="🎣", layout="wide")


# ---------------------------------------------------------------- configuration
def get_setting(name, default=None):
    """Read a setting from the environment first, then from Streamlit secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets.toml file
        return default


# Use a local snarescan_model folder if there is one, otherwise download from Hugging Face Hub.
MODEL_SOURCE = get_setting(
    "SNARESCAN_MODEL", str(DEFAULT_LOCAL_MODEL) if DEFAULT_LOCAL_MODEL.is_dir() else DEFAULT_HUB_MODEL
)
HF_TOKEN = get_setting("HF_TOKEN")
IS_LOCAL = Path(MODEL_SOURCE).is_dir()


# ---------------------------------------------------------------- model loading
@st.cache_resource(show_spinner="Loading the SnareScan model (first start can take ~30 s)…")
def load_model(source, token):
    return SnareScanModel.load(source, token=token, max_length=MAX_LENGTH)


join_email = SnareScanModel.join_email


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


# ---------------------------------------------------------------- examples
EXAMPLES = {
    "🎣 Bank phishing": (
        "Urgent: Your account access will be suspended",
        "Dear Customer,\n\nWe detected unusual sign-in activity on your Northbridge Bank account. "
        "To avoid permanent suspension, please verify your identity within 24 hours by confirming "
        "your username, password and card details at the secure link below:\n\n"
        "http://northbridge-secure-verify.com/login\n\nFailure to respond will result in your account "
        "being locked.\n\nNorthbridge Bank Security Team",
    ),
    "🎣 CEO gift-card scam": (
        "Quick favor",
        "Hi,\n\nAre you at your desk? I'm in back-to-back meetings and need you to buy four $100 gift cards "
        "for a client today. Scratch the backs and send me photos of the codes as soon as possible. "
        "I'll pay you back this afternoon.\n\nThanks,\nRobert\nSent from my phone",
    ),
    "✅ Team meeting notes": (
        "Notes from Thursday's project meeting",
        "Hi team,\n\nThanks for joining the meeting yesterday. As agreed, Ana will finish the data "
        "cleaning by Monday, and I will draft the methodology section. Our next check-in is on "
        "Thursday at 3 PM in Room 204.\n\nLet me know if I missed anything.\n\nBest,\nMarco",
    ),
    "✅ Order shipped": (
        "Your order #48213 has shipped",
        "Hi Jamie,\n\nGood news: your order of 2 items has shipped and should arrive on Friday. "
        "You can track the package any time from the Orders page in your account at "
        "https://www.example-store.com/orders.\n\nThanks for shopping with us!\nExample Store",
    ),
}


# ---------------------------------------------------------------- load
try:
    model = load_model(MODEL_SOURCE, HF_TOKEN)
    info, device = model.info, model.device
except Exception as exc:
    st.title("🎣 SnareScan")
    st.error(
        f"Could not load the model from **{MODEL_SOURCE}**.\n\n"
        "- Running locally: put the `snarescan_model` folder next to `app.py`.\n"
        "- Using Hugging Face Hub: set `SNARESCAN_MODEL` to your repo id "
        "(e.g. `your-username/snarescan-distilbert`) in `.streamlit/secrets.toml` or the app's Secrets, "
        "and `HF_TOKEN` if the repo is private."
    )
    with st.expander("Error details"):
        st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    options = {"Default (0.50)": 0.5}
    if "dev_threshold" in info:
        options[f"Validation-tuned ({info['dev_threshold']:.2f})"] = float(info["dev_threshold"])
    choice = st.radio("Flag as phishing when probability ≥", list(options), index=0)
    threshold = options[choice]
    show_signs = st.toggle("Show warning-sign checklist", value=True)

    st.divider()
    st.header("🧠 Model")
    st.write(f"**Base:** {info.get('base_model', 'distilbert-base-uncased')}")
    st.write(f"**Trained on:** {info.get('training_data', 'Enron-v2 + E-PhishLLM (train split)')}")
    st.write(f"**Loaded from:** {'local folder' if IS_LOCAL else 'Hugging Face Hub'}")
    st.write(f"**Running on:** {device.upper()}")

# ---------------------------------------------------------------- main
st.title("🎣 SnareScan")
st.write("Paste an email and SnareScan estimates whether it is **phishing** or **legitimate**, "
         "using a DistilBERT model fine-tuned on Enron-v2 and E-PhishLLM.")

tab_single, tab_batch, tab_about = st.tabs(["📧 Check one email", "📄 Check a CSV file", "📊 About the model"])

# ----- single email
with tab_single:
    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (name, (subj, body)) in zip(cols, EXAMPLES.items()):
        if col.button(name, use_container_width=True):
            st.session_state["subject"], st.session_state["body"] = subj, body

    left, right = st.columns([3, 2], gap="large")
    with left:
        subject = st.text_input("Subject", key="subject")
        body = st.text_area("Body", key="body", height=260)
        analyze = st.button("Analyze email", type="primary", use_container_width=True)

    with right:
        if analyze:
            text = join_email(subject, body)
            if not text:
                st.warning("Enter a subject or body first.")
            else:
                prob = model.predict_proba([text])[0]
                is_phish = prob >= threshold
                if is_phish:
                    st.error(f"### ⚠️ Likely phishing\nPhishing probability: **{prob:.1%}**")
                else:
                    st.success(f"### ✅ Likely legitimate\nPhishing probability: **{prob:.1%}**")
                st.progress(min(max(prob, 0.0), 1.0), text=f"Threshold {threshold:.2f}")

                n_tokens = model.n_tokens(text)
                if n_tokens > MAX_LENGTH:
                    st.caption(f"This email has {n_tokens} tokens; the model only read the first {MAX_LENGTH}.")

                if show_signs:
                    signs, links = warning_signs(text)
                    st.subheader("Warning-sign checklist")
                    st.caption("Simple rules, separate from the model. Use them to see *why* an email looks suspicious.")
                    if not signs and not links:
                        st.write("No common warning signs found.")
                    for name, hits in signs:
                        st.markdown(f"- **{name}:** " + ", ".join(f"“{h}”" for h in hits))
                    for note in links:
                        st.markdown(f"- {note}")
                    n_signs = len(signs) + len(links)
                    if not is_phish and n_signs >= 3:
                        st.warning("The model says legitimate, but this email has several common phishing signs. "
                                   "Be careful, and verify through an official channel.")
                    elif is_phish and n_signs == 0:
                        st.info("The model flagged this email, but none of the simple warning-sign rules matched. "
                                "It may be reacting to wording or style.")
        else:
            st.info("Pick an example or paste an email, then click **Analyze email**.")

# ----- batch CSV
with tab_batch:
    st.write("Upload a CSV with a **text** column, or **subject** and **body** columns. "
             "If it also has a **label** column (0 = legitimate, 1 = phishing), the scores are shown.")
    upload = st.file_uploader("CSV file", type=["csv"])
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

        progress = st.progress(0.0, text=f"Classifying {len(texts):,} emails…")
        probs, step = [], 64
        for i in range(0, len(texts), step):
            probs += model.predict_proba(texts[i:i + step])
            progress.progress(min(1.0, (i + step) / max(1, len(texts))), text=f"Classified {len(probs):,} / {len(texts):,}")
        progress.empty()

        df["phishing_probability"] = [round(p, 4) for p in probs]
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
            m[0].metric("Accuracy", f"{accuracy_score(yt, yp):.2%}")
            m[1].metric("Phishing F1", f"{f1_score(yt, yp, zero_division=0):.3f}")
            m[2].metric("Precision", f"{precision_score(yt, yp, zero_division=0):.3f}")
            m[3].metric("Recall", f"{recall_score(yt, yp, zero_division=0):.3f}")
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            st.write("Confusion matrix")
            st.dataframe(pd.DataFrame(cm, index=["actual legitimate", "actual phishing"],
                                      columns=["predicted legitimate", "predicted phishing"]))

        st.dataframe(df, use_container_width=True)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button("Download results CSV", buf.getvalue(), "snarescan_predictions.csv", "text/csv")

# ----- about
with tab_about:
    test = info.get("test_at_0.5")
    if test:
        st.subheader("Held-out test results")
        st.caption(f"This saved model on {info.get('test_n', 3451):,} E-PhishLLM emails it never saw in training "
                   "(threshold 0.50).")
        m = st.columns(5)
        m[0].metric("Accuracy", f"{test['accuracy']:.2%}")
        m[1].metric("Phishing F1", f"{test['f1_binary_phishing']:.4f}")
        m[2].metric("Precision", f"{test['precision_phishing']:.4f}")
        m[3].metric("Recall", f"{test['recall_phishing']:.4f}")
        if "auroc" in test:
            m[4].metric("AUROC", f"{test['auroc']:.4f}")
        if "confusion_matrix" in test:
            st.dataframe(pd.DataFrame(test["confusion_matrix"], index=["actual legitimate", "actual phishing"],
                                      columns=["predicted legitimate", "predicted phishing"]))
        hold = info.get("enron_holdout_at_0.5")
        if hold:
            st.write(f"On the Enron-v2 holdout (older emails), phishing F1 is **{hold['f1_binary_phishing']:.4f}**.")
    else:
        st.info("No model_info.json was found, so test scores can't be shown.")

    st.subheader("What these numbers do and don't mean")
    st.markdown(
        "- **Not overfitting.** The test emails were never used in training, and validation and test scores match.\n"
        "- **In-domain only.** Training and test emails come from the same AI generator (E-PhishLLM). "
        "The classes differ in easy ways: phishing emails are shorter, often say “Dear User”, and many contain "
        "`<<link>>` placeholders. A simple TF-IDF model also reaches about 99%.\n"
        "- **New sources are harder.** Our earlier Enron-only model scored only 0.54 F1 on E-PhishLLM, "
        "so expect lower accuracy on real phishing from other sources.\n"
        "- **Use it as a second opinion.** Always verify suspicious emails through official channels."
    )

st.caption("SnareScan is a student research demo. Predictions can be wrong.")
