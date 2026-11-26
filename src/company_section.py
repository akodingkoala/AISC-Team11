"""
Company check section for the Streamlit app.

Adds a "Check the company" box to the app: the user enters the company name,
website and recruiter email, and sees red / green flags from company_check.py.

To use it, add these 2 lines to app.py:
    from src.company_section import show_company_check   # near the top, with the imports
    show_company_check()                                  # where the section should appear
"""

import streamlit as st

try:  # works when imported from app.py at the repo root
    from src.company_check import check_company
except ImportError:
    from company_check import check_company

RISK_STYLE = {
    "low": ("success", "✅ Low company risk"),
    "medium": ("warning", "⚠️ Medium company risk: double-check before applying"),
    "high": ("error", "🚩 High company risk: this may be an impersonation scam"),
}


def show_company_check():
    st.divider()
    st.subheader("🏢 Check the company")
    st.caption("Many scams pretend to be real companies. Compare who they say they are "
               "with how they're contacting you.")

    company = st.text_input("Company name", placeholder="e.g. Amazon")
    col1, col2 = st.columns(2)
    website = col1.text_input("Company website (optional)", placeholder="e.g. amazon.com")
    email = col2.text_input("Recruiter's email (optional)", placeholder="e.g. jobs@amazon.com")

    if st.button("Check company") and company.strip():
        with st.spinner("Looking up the company..."):
            result = check_company(company, website, email)

        kind, label = RISK_STYLE[result["risk"]]
        getattr(st, kind)(label)
        for flag in result["red_flags"]:
            st.write("🚩", flag)
        for flag in result["green_flags"]:
            st.write("✅", flag)
        st.caption("This looks for red flags; it can't prove a company is real or fake.")
