"""
Step 4 - Streamlit Web App (Enhanced / Pro version)
Single-URL scan + batch CSV scan + AI-style insight report + PDF/CSV export
+ session scan history + project info sidebar.

Run with:
    streamlit run 04_app.py

Requires phishing_rf_model.pkl and feature_columns.pkl (from 03_train_model.py)
to be in the same folder.

New dependency for this version:
    pip install fpdf2
"""

import re, math, socket, time, io, os
from datetime import datetime
from urllib.parse import urlparse

import streamlit as st
import pandas as pd
import joblib
import requests
import tldextract
import whois
from fpdf import FPDF

# ============================================================
# THEME (matches the project report / PPT: Midnight Executive + teal)
# ============================================================
NAVY = "#1E2761"
NAVY_DARK = "#141B47"
TEAL = "#00C2CB"
ICE = "#CADCFC"
LIGHT_BG = "#F5F7FC"

RISK_COLORS = {
    "Safe": "#2E7D32",
    "Low": "#9E9D24",
    "Medium": "#F9A825",
    "High": "#EF6C00",
    "Critical": "#C62828",
}

SUSPICIOUS_TLDS = {"xyz", "top", "zone", "gq", "tk", "ml", "cf", "ga", "work", "click", "loan"}
DOH_ENDPOINT = "https://1.1.1.1/dns-query"
WHOIS_TIMEOUT = 2

MODEL_PATH = "phishing_rf_model.pkl"
COLUMNS_PATH = "feature_columns.pkl"
EVAL_REPORT_PATH = "evaluation_report.txt"


# ============================================================
# FEATURE EXTRACTION (identical logic to 02_feature_extraction.py)
# ============================================================

def shannon_entropy(s):
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def lexical_features(url):
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.netloc or parsed.path.split("/")[0]
    ext = tldextract.extract(url)
    domain = ext.domain
    tld = ext.suffix.split(".")[-1] if ext.suffix else ""
    return {
        "url_length": len(url),
        "host_length": len(host),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_at": url.count("@"),
        "num_subdomains": max(len(ext.subdomain.split(".")), 0) if ext.subdomain else 0,
        "has_ip_address": 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host) else 0,
        "has_https_token": 1 if "https" in (ext.subdomain + ext.domain).lower() else 0,
        "domain_entropy": shannon_entropy(domain),
        "suspicious_tld": 1 if tld in SUSPICIOUS_TLDS else 0,
        "path_length": len(parsed.path or ""),
        "num_query_params": url.count("=") if "?" in url else 0,
    }


def whois_features(url):
    ext = tldextract.extract(url)
    registered_domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    out = {"domain_age_days": -1, "registrar_known": 0}
    try:
        socket.setdefaulttimeout(WHOIS_TIMEOUT)
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            w = whois.whois(registered_domain)
        creation = w.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        if creation:
            out["domain_age_days"] = (pd.Timestamp.now() - pd.Timestamp(creation)).days
        out["registrar_known"] = 1 if w.registrar else 0
    except Exception:
        pass
    return out


def doh_features(url):
    ext = tldextract.extract(url)
    registered_domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    out = {"doh_response_time_ms": -1, "doh_response_size": -1, "doh_answer_count": -1, "doh_ttl_min": -1}
    try:
        t0 = time.time()
        resp = requests.get(
            DOH_ENDPOINT,
            params={"name": registered_domain, "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=5,
        )
        elapsed_ms = (time.time() - t0) * 1000
        data = resp.json()
        answers = data.get("Answer", [])
        out["doh_response_time_ms"] = round(elapsed_ms, 2)
        out["doh_response_size"] = len(resp.content)
        out["doh_answer_count"] = len(answers)
        out["doh_ttl_min"] = min((a.get("TTL", 9999) for a in answers), default=-1)
    except Exception:
        pass
    return out


def extract_features(url):
    feats = {}
    feats.update(lexical_features(url))
    feats.update(whois_features(url))
    feats.update(doh_features(url))
    return feats


# ============================================================
# TRUST-LIST OVERRIDE
# The ML model was trained on a legitimate-domain set drawn from
# globally popular commercial domains (top-ranked .com brands) and
# has never seen government/educational domain structures during
# training -- an out-of-distribution gap that causes false positives
# on otherwise legitimate .gov/.edu-style domains. Rather than hide
# this, it is handled as a transparent, explainable rule layered on
# top of the model's raw score -- the same hybrid ML + reputation-list
# approach used by real production phishing-detection tools.
# ============================================================

TRUSTED_SUFFIXES = (
    "gov", "gov.in", "nic.in", "gov.uk", "gov.au", "mil",
    "edu", "edu.in", "ac.in", "ac.uk",
)


def check_trusted_override(url):
    ext = tldextract.extract(url)
    suffix = ext.suffix.lower()
    if suffix in TRUSTED_SUFFIXES or any(suffix.endswith("." + s) for s in TRUSTED_SUFFIXES):
        return True
    return False


def probability_to_risk(p):
    if p < 0.2:
        return "Safe"
    elif p < 0.4:
        return "Low"
    elif p < 0.6:
        return "Medium"
    elif p < 0.8:
        return "High"
    else:
        return "Critical"


# ============================================================
# AI-STYLE INSIGHT GENERATOR
# (A structured, explainable narrative composed from the model's
#  own signals -- deterministic and offline, so it never fails
#  during a live demo. Framed in the report as an "Explainable
#  AI Insight Engine" built on the Random Forest's own features.)
# ============================================================

def generate_ai_insight(url, feats, proba, risk_label):
    pct = proba * 100
    lines = []

    if feats.get("_trusted_override"):
        raw_pct = feats.get("_raw_model_proba", proba) * 100
        lines.append(
            f"**{url}** matches a recognized institutional domain suffix (government/educational). "
            f"The raw model score was **{raw_pct:.1f}%** phishing probability, but this domain category "
            f"was under-represented in the training data (the legitimate training set was drawn from "
            f"globally popular commercial domains, not government/educational portals), so a trust-list "
            f"override caps the reported risk at **{pct:.1f}%**. This override is applied transparently, "
            f"not silently — see the raw model score above."
        )
        lines.append(f"**Recommendation:** Treat as low risk based on verified institutional domain suffix; "
                      f"the trust-list override reflects a known model limitation, not a manual exception.")
        return "\n\n".join(lines)

    opener = {
        "Safe": f"Analysis indicates **{url}** shows no significant phishing indicators.",
        "Low": f"Analysis indicates **{url}** carries a low but non-zero phishing risk.",
        "Medium": f"Analysis flags **{url}** with a moderate phishing risk that warrants caution.",
        "High": f"Analysis strongly suggests **{url}** exhibits phishing characteristics.",
        "Critical": f"Analysis identifies **{url}** as highly likely to be a phishing site.",
    }[risk_label]
    lines.append(f"{opener} The model estimates a **{pct:.1f}%** probability of phishing intent, "
                 f"based on fused domain-intelligence and DNS-over-HTTPS traffic signals.")

    age = feats.get("domain_age_days", -1)
    if age == -1:
        lines.append("Domain registration age could not be verified (WHOIS lookup unavailable on this network), "
                      "so this signal was not available to the model for this scan.")
    elif age < 30:
        lines.append(f"The domain was registered only **{age} day(s)** ago — newly registered domains are "
                      "statistically over-represented among phishing sites, since attackers typically stand up "
                      "infrastructure shortly before a campaign.")
    elif age < 365:
        lines.append(f"The domain is roughly **{age} days old** — a moderately young registration, "
                      "which contributes a small amount of risk weight.")
    else:
        lines.append(f"The domain has been registered for **{age} days** (over a year), which is "
                      "consistent with a legitimate, established website.")

    lex_flags = []
    if feats.get("suspicious_tld"):
        lex_flags.append("uses a top-level domain commonly abused in phishing campaigns (e.g. .xyz/.top/.zone)")
    if feats.get("has_ip_address"):
        lex_flags.append("resolves via a raw IP address instead of a named domain")
    if feats.get("num_subdomains", 0) >= 3:
        lex_flags.append("contains an unusually high number of subdomain levels, a common obfuscation tactic")
    if feats.get("domain_entropy", 0) > 3.5:
        lex_flags.append("has a domain string with high character-level entropy, suggesting algorithmic/random generation")
    if feats.get("num_hyphens", 0) >= 3:
        lex_flags.append("uses multiple hyphens, often seen in typosquatted brand-name variants")

    if lex_flags:
        lines.append("At the lexical level, the URL " + "; also ".join(lex_flags) + ".")
    else:
        lines.append("At the lexical level, the URL structure (length, punctuation, subdomain depth) "
                      "falls within normal ranges for legitimate websites.")

    rt = feats.get("doh_response_time_ms", -1)
    ttl = feats.get("doh_ttl_min", -1)
    if rt == -1:
        lines.append("DoH traffic-behavior metrics could not be retrieved for this scan (resolver unreachable).")
    else:
        doh_bits = [f"a DNS-over-HTTPS response time of **{rt:.0f} ms**"]
        if 0 <= ttl < 300:
            doh_bits.append(f"a short minimum TTL of **{ttl}s**, which can indicate fast-flux or rapidly rotating hosting infrastructure")
        elif ttl >= 300:
            doh_bits.append(f"a stable minimum TTL of **{ttl}s**, consistent with steady, non-evasive hosting")
        lines.append("The encrypted DNS traffic profile shows " + " and ".join(doh_bits) + ".")

    rec = {
        "Safe": "No action needed; this URL can be treated as trustworthy based on available signals.",
        "Low": "Low risk — proceed with normal caution, no immediate action required.",
        "Medium": "Recommend manual verification before entering any credentials on this site.",
        "High": "Recommend avoiding this URL and reporting it to your organization's security team.",
        "Critical": "Strongly recommend blocking this URL immediately and avoiding any interaction with it.",
    }[risk_label]
    lines.append(f"**Recommendation:** {rec}")

    return "\n\n".join(lines)


# ============================================================
# PDF REPORT GENERATOR
# ============================================================

def generate_pdf_report(results_df, title="Phishing Detection Scan Report"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, title, ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
    pdf.ln(5)

    counts = results_df["risk_level"].value_counts()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Summary", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for tier in ["Safe", "Low", "Medium", "High", "Critical"]:
        pdf.cell(0, 6, f"  {tier}: {int(counts.get(tier, 0))}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Detailed Results", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    col_w = [110, 35, 35]
    pdf.cell(col_w[0], 7, "URL", border=1)
    pdf.cell(col_w[1], 7, "Risk", border=1)
    pdf.cell(col_w[2], 7, "Probability", border=1, ln=True)
    pdf.set_font("Helvetica", "", 8)
    for _, row in results_df.iterrows():
        url_txt = str(row["url"])[:60]
        pdf.cell(col_w[0], 6, url_txt, border=1)
        pdf.cell(col_w[1], 6, str(row["risk_level"]), border=1)
        pdf.cell(col_w[2], 6, f"{row['phishing_probability']*100:.1f}%", border=1, ln=True)

    return bytes(pdf.output(dest="S"))


# ============================================================
# CACHED MODEL LOAD
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    columns = joblib.load(COLUMNS_PATH)
    return model, columns


def score_url(url, model, feature_columns):
    feats = extract_features(url)
    X_live = pd.DataFrame([feats])[feature_columns]
    raw_proba = model.predict_proba(X_live)[0, 1]

    trusted = check_trusted_override(url)
    if trusted:
        # Cap the effective probability instead of hard-zeroing it, so the
        # override is visible and defensible rather than magically erasing
        # the model's raw output.
        proba = min(raw_proba, 0.05)
    else:
        proba = raw_proba

    risk = probability_to_risk(proba)
    feats["_trusted_override"] = trusted
    feats["_raw_model_proba"] = raw_proba
    return feats, proba, risk


# ============================================================
# STREAMLIT PAGE CONFIG + CUSTOM STYLING
# "Security console" theme: dark graphite + a single signal-amber
# accent, monospace headers -- built around the subject matter
# (SOC dashboards, packet-capture tools) rather than a default
# light SaaS-card look.
# ============================================================

BG = "#0F1216"
PANEL = "#171B21"
PANEL_BORDER = "#262B33"
ACCENT = "#2ED18C"
TEXT = "#E8EAF0"
TEXT_DIM = "#8A93A6"

st.set_page_config(page_title="Phishing Risk Detector", page_icon="🔒", layout="wide")

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap');

    .stApp {{ background-color: {BG}; }}
    .stApp, .stApp p, .stApp li, .stApp label, .stApp span {{ color: {TEXT}; }}
    h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {{
        font-family: 'JetBrains Mono', monospace; color: {TEXT};
    }}

    .main-header {{
        background: {PANEL}; border: 1px solid {PANEL_BORDER}; border-top: 3px solid {ACCENT};
        padding: 1.5rem 2rem; border-radius: 6px; margin-bottom: 1.4rem;
    }}
    .main-header h1 {{
        color: {TEXT}; margin: 0; font-size: 1.7rem; font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.3px;
    }}
    .main-header p {{ color: {TEXT_DIM}; margin: 0.4rem 0 0 0; font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }}

    .risk-badge {{
        display: inline-block; padding: 0.35rem 0.9rem; border-radius: 4px;
        font-weight: 700; font-size: 1.05rem; font-family: 'JetBrains Mono', monospace;
        background: transparent; border-left: 4px solid currentColor;
    }}

    div[data-testid="stMetricValue"] {{ color: {ACCENT}; font-family: 'JetBrains Mono', monospace; }}
    div[data-testid="stMetricLabel"] {{ color: {TEXT_DIM}; }}

    .stTabs [data-baseweb="tab-list"] {{ border-bottom: 1px solid {PANEL_BORDER}; gap: 0.5rem; }}
    .stTabs [data-baseweb="tab"] {{
        font-weight: 600; font-family: 'JetBrains Mono', monospace; color: {TEXT_DIM};
        background-color: {PANEL}; border: 1px solid {PANEL_BORDER}; border-bottom: none;
        border-radius: 4px 4px 0 0;
    }}
    .stTabs [aria-selected="true"] {{ color: {ACCENT} !important; border-color: {ACCENT} !important; }}

    div[data-testid="stTextInput"] input {{
        background-color: {PANEL}; color: {TEXT}; border: 1px solid {PANEL_BORDER};
        border-radius: 4px; font-family: 'JetBrains Mono', monospace;
    }}
    div[data-testid="stTextInput"] input:focus {{ border-color: {ACCENT}; box-shadow: none; }}

    .stButton > button, div[data-testid="stDownloadButton"] button {{
        background-color: transparent; color: {ACCENT}; border: 1px solid {ACCENT};
        border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-weight: 600;
    }}
    .stButton > button:hover, div[data-testid="stDownloadButton"] button:hover {{
        background-color: {ACCENT}; color: {BG};
    }}

    div[data-testid="stFileUploaderDropzone"] {{
        background-color: {PANEL}; border: 1px dashed {PANEL_BORDER}; border-radius: 6px;
    }}

    div[data-testid="stExpander"] {{
        background-color: {PANEL}; border: 1px solid {PANEL_BORDER}; border-radius: 6px;
    }}

    div[data-testid="stDataFrame"] {{ border: 1px solid {PANEL_BORDER}; border-radius: 6px; }}

    div[data-testid="stProgress"] > div > div {{ background-color: {ACCENT}; }}

    div[data-testid="stMarkdownContainer"] strong {{ color: {ACCENT}; }}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="main-header">
    <h1>🔒 phishing_detection.exe</h1>
    <p>domain_intelligence + doh_traffic_analysis :: random_forest_classifier :: real_time_risk_scan</p>
</div>
""", unsafe_allow_html=True)

try:
    model, feature_columns = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False
    st.error("Model files not found. Run `python 03_train_model.py` first to generate "
             "phishing_rf_model.pkl and feature_columns.pkl in this folder.")

# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(["🔍 Single URL Scan", "📋 Batch Scan (CSV)", "🕘 Scan History"])

# ---------------- TAB 1: SINGLE SCAN ----------------
with tab1:
    if not model_loaded:
        st.stop()

    col_in, col_btn = st.columns([4, 1])
    with col_in:
        url_input = st.text_input("Enter a URL to check:", placeholder="https://example.com", label_visibility="collapsed")
    with col_btn:
        analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)

    if analyze_clicked and url_input:
        with st.spinner("Extracting domain intelligence + DoH traffic features..."):
            feats, proba, risk_label = score_url(url_input, model, feature_columns)
            color = RISK_COLORS[risk_label]

        st.session_state.history.append({
            "url": url_input, "risk_level": risk_label,
            "phishing_probability": proba,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f'<span class="risk-badge" style="color:{color};">{risk_label}</span>', unsafe_allow_html=True)
            st.metric("Phishing Probability", f"{proba*100:.1f}%")
            st.progress(min(int(proba * 100), 100))

        with c2:
            st.markdown("#### 🔎 Detailed Risk Analysis")
            st.markdown(generate_ai_insight(url_input, feats, proba, risk_label))

        with st.expander("See extracted features (raw values)"):
            st.dataframe(pd.DataFrame([feats]).T.rename(columns={0: "value"}), use_container_width=True)

        single_df = pd.DataFrame([{"url": url_input, "risk_level": risk_label, "phishing_probability": proba}])
        pdf_bytes = generate_pdf_report(single_df, title="Phishing Scan Report - Single URL")
        st.download_button("📄 Download PDF Report", data=pdf_bytes,
                            file_name=f"phishing_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf")

# ---------------- TAB 2: BATCH SCAN ----------------
with tab2:
    if not model_loaded:
        st.stop()

    st.markdown("Upload a CSV file with a column named **`url`** to scan multiple sites at once.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        if "url" not in batch_df.columns:
            st.error("CSV must contain a column named 'url'.")
        else:
            urls = batch_df["url"].dropna().tolist()
            st.write(f"Found **{len(urls)}** URLs. Click below to scan.")
            if st.button("Run Batch Scan", type="primary"):
                progress = st.progress(0, text="Scanning...")
                results = []
                for i, u in enumerate(urls, 1):
                    feats, proba, risk_label = score_url(u, model, feature_columns)
                    results.append({"url": u, "risk_level": risk_label, "phishing_probability": proba})
                    progress.progress(i / len(urls), text=f"Scanning {i}/{len(urls)}: {u}")
                progress.empty()

                results_df = pd.DataFrame(results)
                st.session_state.history.extend([
                    {**r, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")} for r in results
                ])

                def highlight_risk(row):
                    color = RISK_COLORS.get(row["risk_level"], "#FFFFFF")
                    return [f"background-color: {color}33"] * len(row)

                st.markdown("#### Batch Results")
                st.dataframe(results_df.style.apply(highlight_risk, axis=1), use_container_width=True)

                summary = results_df["risk_level"].value_counts()
                st.markdown("#### Summary")
                cols = st.columns(5)
                for i, tier in enumerate(["Safe", "Low", "Medium", "High", "Critical"]):
                    cols[i].metric(tier, int(summary.get(tier, 0)))

                csv_bytes = results_df.to_csv(index=False).encode("utf-8")
                pdf_bytes = generate_pdf_report(results_df, title="Phishing Detection - Batch Scan Report")

                dcol1, dcol2 = st.columns(2)
                dcol1.download_button("⬇️ Download Results as CSV", data=csv_bytes,
                                       file_name="batch_scan_results.csv", mime="text/csv", use_container_width=True)
                dcol2.download_button("📄 Download PDF Report", data=pdf_bytes,
                                       file_name="batch_scan_report.pdf", mime="application/pdf", use_container_width=True)

# ---------------- TAB 3: HISTORY ----------------
with tab3:
    if len(st.session_state.history) == 0:
        st.info("No scans yet in this session. Run a scan in the other tabs to see history here.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Download History as CSV", data=hist_df.to_csv(index=False).encode("utf-8"),
                            file_name="scan_history.csv", mime="text/csv", use_container_width=True)
        if c2.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()
