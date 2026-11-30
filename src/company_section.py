"""
Company check section for the Streamlit app.

Adds a "Check the company" box to the app: the user enters the company name,
website and recruiter email, and sees red / green flags from company_check.py.

To use it, add these 2 lines to app.py:
    from src.company_section import show_company_check   # near the top, with the imports
    show_company_check()                                  # where the section should appear
"""

import html

import streamlit as st

try:  # works when imported from app.py at the repo root
    from src.company_check import check_company
except ImportError:
    from company_check import check_company

RISK_STYLE = {  # (color, label, verdict)
    "low": ("#2FA872", "✨ Low company risk", "No obvious impersonation signs"),
    "medium": ("#E8961E", "👀 Medium company risk", "Double-check before applying"),
    "high": ("#E5537A", "🚩 High company risk", "This may be an impersonation scam"),
}


def show_company_check():
    with st.container(border=True):
        st.markdown('<div class="section-title">🏢 Check the company</div>'
                    '<div class="section-sub">Many scams pretend to be real companies. Compare who they '
                    'say they are with how they\'re contacting you.</div>', unsafe_allow_html=True)
        company = st.text_input("Company name", placeholder="e.g. Amazon")
        col1, col2 = st.columns(2)
        website = col1.text_input("Company website (optional)", placeholder="e.g. amazon.com")
        email = col2.text_input("Recruiter's email (optional)", placeholder="e.g. jobs@amazon.com")
        clicked = st.button("🔎 Check company", use_container_width=True)

    if clicked and not company.strip():
        st.info("Enter a company name first.")
        st.session_state.pop("company_result", None)
    elif clicked:
        with st.spinner("Looking up the company..."):
            # Kept in session state so it stays on screen when the posting check runs.
            st.session_state["company_result"] = (company, check_company(company, website, email))

    if "company_result" in st.session_state:
        company, result = st.session_state["company_result"]
        color, label, verdict = RISK_STYLE[result["risk"]]
        flags = "".join(f'<div class="flag red"><b>🚩 RED</b> {html.escape(f)}</div>'
                        for f in result["red_flags"])
        flags += "".join(f'<div class="flag green"><b>💚 GREEN</b> {html.escape(f)}</div>'
                         for f in result["green_flags"])
        st.markdown(f"""
<div class="result" style="--c:{color}">
  <div class="label">{label}</div><div class="verdict">{verdict}</div>
  <div class="advice">{html.escape(company)}</div>
</div>{flags}""", unsafe_allow_html=True)
        st.caption("This looks for red flags; it can't prove a company is real or fake.")
