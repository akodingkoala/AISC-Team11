"""
Company red-flag check.

Given a company name (and optionally its website and the recruiter's contact
email), look for signs that the posting isn't really from that company.

This is NOT a "real vs fake company" verdict:
  - scammers often borrow real company names, and
  - small or new companies may have no online footprint.
So it returns red flags and green flags with plain-English reasons.

Try it:  python src/company_check.py "Stripe" --website stripe.com --email jobs@stripe.com
"""

import argparse
import re
import socket
from urllib.parse import urlparse

import requests

HEADERS = {"User-Agent": "AISC-Team11-scam-checker/1.0 (student project)"}
TIMEOUT = 6  # seconds per lookup

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "aol.com", "icloud.com",
    "protonmail.com", "proton.me", "gmx.com", "mail.com", "yandex.com", "zoho.com",
}
JOB_WORDS = ("career", "job", "hiring", "hire", "recruit", "hr", "work", "apply", "talent", "staff")
COMPANY_SUFFIXES = {"inc", "llc", "ltd", "co", "corp", "corporation", "company",
                    "group", "the", "and", "of", "technologies", "solutions"}


# ---------------------------------------------------------------- helpers
def clean_domain(value: str) -> str:
    """'https://www.Stripe.com/jobs' -> 'stripe.com'; 'hr@stripe.com' -> 'stripe.com'."""
    if not value:
        return ""
    value = value.strip().lower()
    if "@" in value:
        value = value.split("@")[-1]
    if "://" not in value:
        value = "http://" + value
    host = urlparse(value).hostname or ""
    return host[4:] if host.startswith("www.") else host


def name_tokens(company: str) -> list[str]:
    """'Acme Technologies, Inc.' -> ['acme']"""
    words = re.findall(r"[a-z0-9]+", company.lower())
    return [w for w in words if w not in COMPANY_SUFFIXES and len(w) > 1]


def lookalike_domain(domain: str, tokens: list[str]) -> bool:
    """'amazon-careers-hiring.net' for Amazon -> True; 'amazon.com' or 'careers.amazon.com' -> False."""
    parts = domain.split(".")
    if len(parts) < 2 or not tokens:
        return False
    label = parts[-2]  # the main part of the domain, e.g. 'amazon-careers-hiring'
    has_name = any(t in label for t in tokens)
    return has_name and label not in ("".join(tokens), "-".join(tokens)) and any(w in label for w in JOB_WORDS)


def same_site(email_domain: str, site_domain: str) -> bool:
    """True if careers.stripe.com and stripe.com belong together."""
    return bool(email_domain and site_domain) and (
        email_domain == site_domain
        or email_domain.endswith("." + site_domain)
        or site_domain.endswith("." + email_domain)
    )


# ---------------------------------------------------------------- online lookups
def domain_resolves(domain: str) -> bool:
    try:
        socket.gethostbyname(domain)
        return True
    except OSError:
        return False


def website_responds(domain: str) -> bool:
    for scheme in ("https", "http"):
        try:
            r = requests.get(f"{scheme}://{domain}", headers=HEADERS, timeout=TIMEOUT,
                             allow_redirects=True)
            if r.status_code < 500:
                return True
        except requests.RequestException:
            continue
    return False


def wikipedia_match(company: str) -> str | None:
    """Return a matching Wikipedia article title, or None."""
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": f"{company} company",
                    "format": "json", "srlimit": 3},
            headers=HEADERS, timeout=TIMEOUT,
        )
        r.raise_for_status()
        tokens = name_tokens(company)
        for hit in r.json().get("query", {}).get("search", []):
            title = hit["title"].lower()
            if tokens and all(t in title for t in tokens):
                return hit["title"]
    except (requests.RequestException, ValueError):
        return None
    return None


# ---------------------------------------------------------------- main check
def check_company(company: str, website: str = "", email: str = "", online: bool = True) -> dict:
    """
    Returns {"risk": "low"|"medium"|"high", "red_flags": [...], "green_flags": [...]}.
    online=False skips internet lookups (handy for testing without wifi).
    """
    red, green = [], []
    site = clean_domain(website)
    email_domain = clean_domain(email)
    tokens = name_tokens(company)

    # 1. Free email provider instead of a company address
    if email_domain in FREE_EMAIL_DOMAINS:
        red.append(f"Recruiter uses a free email ({email_domain}), not a company address.")
    elif email_domain:
        # 2. Email domain matches the company's website
        if site and same_site(email_domain, site):
            green.append(f"Email domain matches the company website ({site}).")
        elif site:
            red.append(f"Email domain ({email_domain}) doesn't match the website ({site}).")
        # 3. Company name appears in the email domain
        if tokens and not any(t in email_domain for t in tokens):
            red.append(f"Company name doesn't appear in the email domain ({email_domain}).")

    # 4. Company name appears in the website domain
    if site and tokens and not any(t in site for t in tokens):
        red.append(f"Company name doesn't appear in the website address ({site}).")

    # 5. Lookalike domain, e.g. amazon-careers-hiring.net instead of amazon.com
    for d in {site, email_domain} - {""}:
        if d not in FREE_EMAIL_DOMAINS and lookalike_domain(d, tokens):
            red.append(f"{d} looks like a lookalike domain. Real companies hire from their main "
                       "domain (e.g. careers.company.com), not company-jobs-hiring.net.")

    if online:
        # 6. Website exists
        if site:
            if domain_resolves(site) and website_responds(site):
                green.append(f"Website {site} is online.")
            else:
                red.append(f"Website {site} doesn't load or doesn't exist.")
        # 7. Company found on Wikipedia (only a green flag; absence is NOT a red flag)
        title = wikipedia_match(company)
        if title:
            green.append(f"Found on Wikipedia: “{title}”. Note: scammers often borrow real company names.")
            if email_domain in FREE_EMAIL_DOMAINS:
                red.append(f"{company} is a well-known company, and it wouldn't recruit from a "
                           f"{email_domain} address. This is a common impersonation scam.")

    if not website and not email:
        red.append("No website or contact email given, so it can't be checked against the company.")

    risk = "high" if len(red) >= 2 else "medium" if red else "low"
    return {"company": company, "risk": risk, "red_flags": red, "green_flags": green}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("company")
    p.add_argument("--website", default="")
    p.add_argument("--email", default="")
    p.add_argument("--offline", action="store_true", help="skip internet lookups")
    a = p.parse_args()
    result = check_company(a.company, a.website, a.email, online=not a.offline)
    print(f"\n{result['company']}: {result['risk'].upper()} risk")
    for f in result["red_flags"]:
        print("  RED:  ", f)
    for f in result["green_flags"]:
        print("  GREEN:", f)
