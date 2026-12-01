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
    from src.pixels import pixel_svg
except ImportError:
    from company_check import check_company
    from pixels import pixel_svg

RISK_STYLE = {  # (color, label, verdict, icon)
    "low": ("#2FA872", "LOW COMPANY RISK", "No obvious impersonation signs", "shield"),
    "medium": ("#E8961E", "MEDIUM COMPANY RISK", "Double-check before applying", "warn"),
    "high": ("#E5537A", "HIGH COMPANY RISK", "This may be an impersonation scam", "flag"),
}


def show_company_check():
    with st.container(border=True):
        st.markdown(f'<div class="section-title pxf">{pixel_svg("house", 5)} Check the company</div>'
                    '<div class="section-sub">Many scams pretend to be real companies. Compare who they '
                    'say they are with how they\'re contacting you.</div>', unsafe_allow_html=True)
        company = st.text_input("Company name", placeholder="e.g. Amazon")
        col1, col2 = st.columns(2)
        website = col1.text_input("Company website (optional)", placeholder="e.g. amazon.com")
        email = col2.text_input("Recruiter's email (optional)", placeholder="e.g. jobs@amazon.com")
        clicked = st.button("Check company", use_container_width=True)

    if clicked and not company.strip():
        st.info("Enter a company name first.")
        st.session_state.pop("company_result", None)
    elif clicked:
        with st.spinner("Looking up the company..."):
            # Kept in session state so it stays on screen when the posting check runs.
            st.session_state["company_result"] = (company, check_company(company, website, email))

    if "company_result" in st.session_state:
        company, result = st.session_state["company_result"]
        color, label, verdict, icon = RISK_STYLE[result["risk"]]
        level = result["risk"]
        flags = "".join(f'<div class="flag red">{pixel_svg("red_dot", 3)}<b class="pxf">RED</b> '
                        f'<span>{html.escape(f)}</span></div>' for f in result["red_flags"])
        flags += "".join(f'<div class="flag green">{pixel_svg("green_dot", 3)}<b class="pxf">GREEN</b> '
                         f'<span>{html.escape(f)}</span></div>' for f in result["green_flags"])
        st.markdown(f"""
<div class="result glow-{level}" style="--c:{color}">
  <div class="head"><div class="icon {level}">{pixel_svg(icon, 5)}</div>
    <div><div class="label pxf">{label}</div><div class="verdict pxf">{verdict}</div>
    <div class="advice">{html.escape(company)}</div></div></div>
</div>{flags}""", unsafe_allow_html=True)
        st.caption("This looks for red flags; it can't prove a company is real or fake.")
