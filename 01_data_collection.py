"""
Step 1 - Data Collection
Builds a labeled dataset of phishing (1) and legitimate (0) URLs.

Sources (both free, no API key needed):
- Phishing URLs : mitchellkrogza/Phishing.Database (GitHub, actively maintained)
- Legit domains : opendns/public-domain-lists (GitHub, top 10k legitimate domains)

Output: urls_dataset.csv  with columns [url, label]
"""

import pandas as pd
import requests
import random

# ---- CONFIG ----
N_PHISH = 1500      # how many phishing URLs to sample
N_LEGIT = 1500       # how many legit URLs to sample
RANDOM_SEED = 42

PHISH_SOURCE = "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt"
LEGIT_SOURCE = "https://raw.githubusercontent.com/opendns/public-domain-lists/master/opendns-top-domains.txt"


def fetch_phishing_urls(n=N_PHISH):
    print("Downloading phishing URL list...")
    resp = requests.get(PHISH_SOURCE, timeout=30)
    resp.raise_for_status()
    lines = [l.strip() for l in resp.text.splitlines() if l.strip().startswith("http")]
    random.seed(RANDOM_SEED)
    sample = random.sample(lines, min(n, len(lines)))
    print(f"  -> got {len(sample)} phishing URLs (from {len(lines)} available)")
    return sample


def fetch_legit_urls(n=N_LEGIT):
    print("Downloading legitimate domain list...")
    resp = requests.get(LEGIT_SOURCE, timeout=30)
    resp.raise_for_status()
    domains = [l.strip() for l in resp.text.splitlines() if l.strip()]
    # list is ranked by popularity -> top domains are the most trustworthy
    sample = domains[:n]
    urls = [f"https://{d}" for d in sample]
    print(f"  -> got {len(urls)} legitimate URLs (from {len(domains)} available)")
    return urls


def main():
    legit_urls = fetch_legit_urls()
    phish_urls = fetch_phishing_urls(n=len(legit_urls))  # keep classes balanced

    df = pd.DataFrame({
        "url": phish_urls + legit_urls,
        "label": [1] * len(phish_urls) + [0] * len(legit_urls)
    })

    df = df.drop_duplicates(subset="url").sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df.to_csv("urls_dataset.csv", index=False)
    print(f"\nSaved urls_dataset.csv with {len(df)} rows")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
