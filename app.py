"""
SafeCheck CUNY - Demo app
Run:  streamlit run app.py
Needs: model.joblib (from train_model.py). Charts/map come from analysis.py (outputs/).
Privacy: nothing the user pastes is saved or logged.
"""
import os
import re
import html
from urllib.parse import urlparse
import joblib
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="SafeCheck CUNY", page_icon="🛡️", layout="wide")

# ---------- Your real numbers (edit if you rerun the analysis) ----------
STATS = [
    ("6,949", "NYC fraud & ID-theft reports", "NYPD, Jan–Sep 2026"),
    ("$2.29M", "refunded to New Yorkers", "after DCWP complaints"),
    ("8 in 10", "CUNY-style scams caught", "by our AI model"),
    ("17", "NYC ZIP codes need help most", "low internet + little free Wi-Fi"),
]

# ---------- Styling ----------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {
  background: linear-gradient(120deg, #0b1f4d 0%, #1d4ed8 55%, #7c3aed 100%);
  border-radius: 22px; padding: 34px 38px; color: white; margin-bottom: 22px;
  box-shadow: 0 10px 30px rgba(29,78,216,.35);
}
.hero h1 {font-size: 2.6rem; margin: 0 0 6px 0; color: white;}
.hero p {font-size: 1.1rem; opacity: .92; margin: 0;}
.pill {display:inline-block; background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.3);
  padding: 4px 12px; border-radius: 999px; font-size: .8rem; margin: 12px 6px 0 0;}
.stat {background: #151a2e; border: 1px solid #262d4a; border-radius: 16px; padding: 18px 18px;
  height: 100%;}
.stat .big {font-size: 1.9rem; font-weight: 800; color: #60a5fa; line-height: 1.1;}
.stat .lbl {font-size: .95rem; color: #e5e7eb; margin-top: 4px;}
.stat .src {font-size: .75rem; color: #8b93b0; margin-top: 2px;}
.verdict {border-radius: 18px; padding: 22px 26px; margin: 6px 0 14px 0;}
.v-high {background: linear-gradient(90deg,#7f1d1d,#b91c1c);}
.v-mid  {background: linear-gradient(90deg,#78350f,#d97706);}
.v-low  {background: linear-gradient(90deg,#064e3b,#059669);}
.verdict h2 {margin: 0; color: white; font-size: 1.8rem;}
.verdict p {margin: 4px 0 0 0; color: rgba(255,255,255,.9);}
.meter {height: 14px; background: #262d4a; border-radius: 999px; overflow: hidden; margin: 6px 0 18px 0;}
.meter > div {height: 100%; border-radius: 999px;
  background: linear-gradient(90deg,#10b981,#f59e0b 50%,#ef4444);}
.flag {background:#1f2440; border-left: 4px solid #ef4444; padding: 10px 14px; border-radius: 10px; margin-bottom: 8px;}
.msgbox {background:#11152a; border:1px solid #262d4a; border-radius: 14px; padding: 16px 18px; line-height: 1.7;}
.msgbox mark {background: rgba(239,68,68,.25); color: #fecaca; border-bottom: 2px solid #ef4444; padding: 0 3px; border-radius: 4px;}
.step {background:#151a2e; border:1px solid #262d4a; border-radius: 14px; padding: 14px 16px; margin-bottom: 10px;}
.footer {color:#8b93b0; font-size:.8rem; text-align:center; margin-top: 30px;}
</style>
""", unsafe_allow_html=True)

# ---------- Red-flag rules (explainable part) ----------
RULES = [
    ("⏰ Urgency or threats", r"\b(urgent|immediately|within \d+ ?(?:hrs|hours|minutes)|today|final notice|suspend\w*|deactivat\w*|locked|shut off|arrest|warrant|lose your)\b"),
    ("🔑 Asks for your login or password", r"\b(password|log ?in|sign ?in|verify your (?:account|identity)|confirm your (?:password|account|username))\b"),
    ("🪪 Asks for sensitive info", r"\b(ssn|social security|date of birth|card number|pin|bank info|routing)\b"),
    ("💸 Asks you to pay a fee", r"\b((?:processing|activation|enrollment) fee|deposit|pay now)\b"),
    ("🎁 Weird payment method", r"\b(gift cards?|zelle|cash ?app|venmo|wire|prepaid card|bitcoin|crypto)\b"),
    ("🎰 Too good to be true", r"\b(congrats?\w*|you (?:won|were selected|qualify)|free (?:tablet|laptop|money)|\$\d{3,}/week)\b"),
    ("🏛️ Claims to be a school or agency", r"\b(cuny|cunyfirst|brightspace|fafsa|irs|dept of finance|citypay|con ?edison|usps|omny|big apple connect)\b"),
]
IMPERSONATION = RULES[-1][0]
LINK = re.compile(r"(https?://[^\s]+|www\.[^\s]+|\b[\w-]+\.(?:com|net|org|co|info|top|click|xyz|io)\b[^\s]*)", re.I)
TRUSTED = ("cuny.edu", "nyc.gov", "ny.gov", "studentaid.gov", "irs.gov")


def is_trusted(link: str) -> bool:
    """True only if the link's real host IS a trusted domain (or a subdomain of it).
    'cuny.edu.verify-login.com' and 'nyc.gov-pay.click' are NOT trusted."""
    url = link if "://" in link else "http://" + link
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in TRUSTED)


def analyze(msg: str):
    flags, spans = [], []
    for name, pat in RULES:
        hits = list(re.finditer(pat, msg, re.I))
        if hits:
            flags.append(name)
            spans += [(m.start(), m.end()) for m in hits]
    for m in LINK.finditer(msg):
        if not is_trusted(m.group(0)):
            flags.append(f"🔗 Link to an unofficial site: {m.group(0)}")
            spans.append((m.start(), m.end()))
    # Mentioning CUNY alone is normal - only show it alongside another flag
    if flags == [IMPERSONATION]:
        flags, spans = [], []
    return flags, spans


def rule_score(flags):
    """Each danger sign adds 1/3. Naming CUNY/an agency is shown but NOT counted:
    real CUNY notices mention CUNY too."""
    danger = [f for f in flags if f != IMPERSONATION]
    return min(len(danger) / 3, 1.0)


def highlight(msg: str, spans):
    """Escape the user's text (no HTML injection) and wrap red-flag spans in <mark>."""
    spans = sorted(spans)
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    out, last = [], 0
    for s, e in merged:
        out.append(html.escape(msg[last:s]))
        out.append(f"<mark>{html.escape(msg[s:e])}</mark>")
        last = e
    out.append(html.escape(msg[last:]))
    return "".join(out).replace("\n", "<br>")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib") if os.path.exists("model.joblib") else None


model = load_model()

# ---------- Hero ----------
st.markdown("""
<div class="hero">
  <h1>🛡️ SafeCheck CUNY</h1>
  <p>Got a sketchy text about your financial aid, a job, or an apartment? Paste it. Know in seconds.</p>
  <span class="pill">🤖 AI + red-flag rules</span>
  <span class="pill">📊 Built on NYC Open Data</span>
  <span class="pill">🔒 Nothing you paste is saved</span>
</div>
""", unsafe_allow_html=True)

cols = st.columns(4)
for col, (big, lbl, src) in zip(cols, STATS):
    col.markdown(f'<div class="stat"><div class="big">{big}</div><div class="lbl">{lbl}</div>'
                 f'<div class="src">{src}</div></div>', unsafe_allow_html=True)
st.write("")

tab_check, tab_data, tab_map, tab_how = st.tabs(["🔍 Check a message", "📊 NYC fraud data", "🗺️ Fraud map", "⚙️ How it works"])

# ---------- Tab 1: Checker ----------
with tab_check:
    examples = {
        "💰 Fake financial aid": "URGENT: Your CUNY financial aid refund of $1,850 is on hold. Verify your identity within 24 hrs at http://cuny-aid-refund.co/verify",
        "💼 Fake job": "Hi! Remote assistant job for a CUNY professor, $500/week. We'll mail you a check - deposit it and send back the extra by Zelle.",
        "🏠 Fake apartment": "Room for rent in Brooklyn, $650. I'm out of the country so send the deposit by Cash App and I'll mail the keys.",
        "✅ Real notice": "Reminder: Spring registration opens next Monday. Check your enrollment appointment in CUNYfirst under Student Center.",
    }
    st.caption("Try an example:")
    ecols = st.columns(len(examples))
    for c, (label, text) in zip(ecols, examples.items()):
        if c.button(label, width="stretch"):
            st.session_state["msg"] = text

    msg = st.text_area("Paste the message", key="msg", height=130,
                       placeholder="e.g. 'Your CUNYfirst account will be locked today. Log in here...'",
                       label_visibility="collapsed")
    go = st.button("🔍 Check it", type="primary", width="stretch")

    if go and msg.strip():
        flags, spans = analyze(msg)
        prob = float(model.predict_proba([msg])[0][1]) if model else None
        rs = rule_score(flags)
        score = max(prob, rs) if prob is not None else rs

        if score >= 0.7:
            cls, title, sub = "v-high", "🚨 High risk: this looks like a scam", "Don't click, don't reply, don't pay."
        elif score >= 0.4:
            cls, title, sub = "v-mid", "⚠️ Suspicious: be careful", "Double-check with the official source before doing anything."
        else:
            cls, title, sub = "v-low", "✅ Looks OK", "No strong scam signs, but stay alert."
        st.markdown(f'<div class="verdict {cls}"><h2>{title}</h2><p>{sub}</p></div>', unsafe_allow_html=True)

        st.markdown(f"**Risk score: {score:.0%}**")
        st.markdown(f'<div class="meter"><div style="width:{max(score, 0.03) * 100:.0f}%"></div></div>',
                    unsafe_allow_html=True)

        left, right = st.columns([3, 2])
        with left:
            st.markdown("**What we spotted in the message**")
            st.markdown(f'<div class="msgbox">{highlight(msg, spans)}</div>', unsafe_allow_html=True)
            if prob is not None:
                st.caption(f"🤖 AI model: {prob:.0%} chance of scam · 🚩 Rules: {len(flags)} red flag(s)")
        with right:
            st.markdown("**Red flags**")
            if flags:
                for f in flags:
                    st.markdown(f'<div class="flag">{html.escape(f)}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="step">No common red flags found 👍</div>', unsafe_allow_html=True)

        if score >= 0.4:
            st.markdown("#### 🧭 What to do next")
            a, b, c = st.columns(3)
            a.markdown('<div class="step"><b>1. Don\'t engage</b><br>Don\'t click links or reply. Go to <b>cuny.edu</b> or '
                       '<b>studentaid.gov</b> yourself.</div>', unsafe_allow_html=True)
            b.markdown('<div class="step"><b>2. Ask the real source</b><br>Contact your campus <b>IT Service Desk</b> or '
                       '<b>Financial Aid Office</b>.</div>', unsafe_allow_html=True)
            c.markdown('<div class="step"><b>3. Report it</b><br>Lost money? File with <b>NYC DCWP</b> or call <b>311</b>. '
                       'Get the free <b>NYC Secure</b> app.</div>', unsafe_allow_html=True)
    elif go:
        st.info("Paste a message first 🙂")

# ---------- Tab 2: Data ----------
with tab_data:
    st.markdown("### What NYC's data tells us")
    findings = "outputs/key_findings.txt"
    if os.path.exists(findings):
        st.markdown(open(findings).read())
    charts = [
        ("01_nypd_fraud_monthly.png", "Fraud reports per month (2026)"),
        ("02_nypd_fraud_by_borough.png", "By borough"),
        ("04_nypd_victim_age.png", "Victims by age group"),
        ("09_complaints_vs_no_internet.png", "Less internet ↔ more consumer complaints"),
        ("03_nypd_fraud_types.png", "Top fraud types"),
        ("07_dcwp_complaint_codes.png", "Top DCWP complaint types"),
    ]
    existing = [(f, t) for f, t in charts if os.path.exists(os.path.join("outputs", f))]
    if not existing:
        st.info("Run `python analysis.py` to generate the charts.")
    for i in range(0, len(existing), 2):
        c1, c2 = st.columns(2)
        for col, (f, t) in zip((c1, c2), existing[i:i + 2]):
            col.markdown(f"**{t}**")
            col.image(os.path.join("outputs", f), width="stretch")

# ---------- Tab 3: Map ----------
with tab_map:
    st.markdown("### Where fraud is reported, with CUNY campuses 🎓")
    st.caption("Heat = NYPD fraud & identity-theft reports, Jan–Sep 2026. Use the layer button (top right) for satellite view.")
    mp = "outputs/05_fraud_heatmap.html"
    if os.path.exists(mp):
        import base64
        b64 = base64.b64encode(open(mp, "rb").read()).decode()
        components.iframe(f"data:text/html;base64,{b64}", height=560)
    else:
        st.info("Run `python analysis.py` to generate the map.")

# ---------- Tab 4: How it works ----------
with tab_how:
    st.markdown("### How SafeCheck works")
    a, b, c = st.columns(3)
    a.markdown('<div class="step"><b>🤖 AI model</b><br>TF-IDF + logistic regression trained on 5,500+ labeled texts '
               'plus CUNY-style scam examples. <b>99%</b> on standard spam, <b>80%</b> on CUNY-specific scams.</div>',
               unsafe_allow_html=True)
    b.markdown('<div class="step"><b>🚩 Red-flag rules</b><br>Explainable checks for urgency, password requests, '
               'gift cards/Zelle, and fake links, so students see <i>why</i>.</div>', unsafe_allow_html=True)
    c.markdown('<div class="step"><b>📊 NYC Open Data</b><br>NYPD fraud complaints, DCWP consumer complaints, and '
               'broadband adoption by ZIP show where help is needed most.</div>', unsafe_allow_html=True)
    st.markdown("**Builds on:** NYC Cyber Command's *NYC Secure* app · OTI's Digital Equity Roadmap · DCWP consumer protection")
    st.markdown("**Privacy:** messages are checked in memory and never stored or logged.")

st.markdown('<div class="footer">SafeCheck CUNY · AI Innovation Challenge: Tech for Change · '
            'A helper, not a guarantee. When in doubt, check the official source.</div>', unsafe_allow_html=True)
