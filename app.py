"""
SafeCheck CUNY - Step 3: Demo app
Run:  streamlit run app.py
Needs: model.joblib (from train_model.py). Optional: outputs/ charts from analysis.py
Privacy: nothing the user pastes is saved or logged.
"""
import os
import re
import joblib
import streamlit as st

st.set_page_config(page_title="SafeCheck CUNY", page_icon="🛡️", layout="centered")

# ---------- Red-flag rules (explainable part) ----------
RULES = [
    ("Urgency / threat", r"\b(urgent|immediately|within \d+ ?(hrs|hours|minutes)|today|final notice|suspend|deactivat|locked|shut off|arrest|warrant|lose your)\b"),
    ("Asks for login or password", r"\b(password|log ?in|sign ?in|verify your (account|identity)|confirm your (password|account|username))\b"),
    ("Asks for sensitive info", r"\b(ssn|social security|date of birth|card number|pin|bank info|routing)\b"),
    ("Asks for money / fee", r"(\$\d+.*\b(fee|deposit|pay)\b|\b(processing|activation|enrollment) fee\b)"),
    ("Unusual payment method", r"\b(gift card|zelle|cash ?app|venmo|wire|prepaid card|bitcoin|crypto)\b"),
    ("Too good to be true", r"\b(congrat|you (won|were selected|qualify)|free (tablet|laptop|money)|\$\d{3,}/week)\b"),
    ("Impersonates a school / agency", r"\b(cuny|cunyfirst|brightspace|fafsa|irs|dept of finance|citypay|con ?edison|usps|omny|big apple connect)\b"),
]
LINK = re.compile(r"(https?://[^\s]+|www\.[^\s]+|\b[\w-]+\.(com|net|org|co|info|top|click|xyz|io)\b[^\s]*)", re.I)
TRUSTED = ("cuny.edu", "nyc.gov", "ny.gov", "studentaid.gov", "irs.gov")


def red_flags(msg: str):
    flags = [name for name, pat in RULES if re.search(pat, msg, re.I)]
    links = [l[0] for l in LINK.findall(msg)]
    risky = [l for l in links if not any(t in l.lower() for t in TRUSTED)]
    if risky:
        flags.append(f"Link to an unofficial site: {', '.join(risky[:3])}")
    # impersonation alone is normal (real CUNY emails mention CUNY) - only counts with another flag
    if flags == ["Impersonates a school / agency"]:
        flags = []
    return flags


@st.cache_resource
def load_model():
    return joblib.load("model.joblib") if os.path.exists("model.joblib") else None


model = load_model()

# ---------- UI ----------
st.title("🛡️ SafeCheck CUNY")
st.caption("Paste a suspicious text, email, or DM. We check it for scam signs. Nothing you paste is saved.")

examples = {
    "Fake financial aid": "URGENT: Your CUNY financial aid refund of $1,850 is on hold. Verify your identity within 24 hrs at http://cuny-aid-refund.co/verify",
    "Fake job": "Hi! Remote assistant job for a CUNY professor, $500/week. We'll mail you a check - deposit it and send back the extra by Zelle.",
    "Real notice": "Reminder: Spring registration opens next Monday. Check your enrollment appointment in CUNYfirst under Student Center.",
}
cols = st.columns(len(examples))
for col, (label, text) in zip(cols, examples.items()):
    if col.button(label):
        st.session_state["msg"] = text

msg = st.text_area("Message", key="msg", height=150, placeholder="Paste the message here...")

if st.button("Check it", type="primary") and msg.strip():
    flags = red_flags(msg)
    prob = float(model.predict_proba([msg])[0][1]) if model else None

    # Combine model score with rule count
    rule_score = min(len(flags) / 3, 1.0)
    score = max(prob, rule_score) if prob is not None else rule_score

    if score >= 0.7:
        st.error(f"### 🚨 High risk ({score:.0%})")
    elif score >= 0.4:
        st.warning(f"### ⚠️ Suspicious ({score:.0%})")
    else:
        st.success(f"### ✅ Looks OK ({score:.0%})")

    if prob is not None:
        st.write(f"**AI model score:** {prob:.0%} chance of scam")
    if flags:
        st.write("**Red flags found:**")
        for f in flags:
            st.write(f"- {f}")
    else:
        st.write("No common red flags found.")

    if score >= 0.4:
        st.write("**What to do:**")
        st.write("""
- Don't click links or reply. Go to the official site yourself (e.g. **cuny.edu**, **studentaid.gov**).
- Never send passwords, SSN, or pay with gift cards / Zelle / Cash App to someone you don't know.
- CUNY-related: contact your **campus IT Service Desk** or **Financial Aid Office**.
- Lost money or a business scammed you: file with **NYC DCWP** (nyc.gov/consumers) or call **311**.
- Protect your phone on public Wi-Fi: get the free **NYC Secure** app (NYC Cyber Command).
""")
    st.caption("SafeCheck is a helper, not a guarantee. When in doubt, check with the official source.")

# ---------- Data tab ----------
with st.expander("📊 Why this matters: NYC fraud data"):
    findings = "outputs/key_findings.txt"
    if os.path.exists(findings):
        st.markdown(open(findings).read())
    for img in ["01_nypd_fraud_monthly.png", "04_nypd_victim_age.png", "09_complaints_vs_no_internet.png"]:
        p = os.path.join("outputs", img)
        if os.path.exists(p):
            st.image(p)
    if not os.path.exists(findings):
        st.write("Run `python analysis.py` first to show charts here.")
