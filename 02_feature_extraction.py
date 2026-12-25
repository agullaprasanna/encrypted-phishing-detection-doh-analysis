"""
Step 2 - Feature Extraction
Reads urls_dataset.csv and builds a feature table combining:
  A) Domain Intelligence features  (lexical + WHOIS)
  B) DoH Traffic-behavior features  (via a real DoH resolver query)

Output: features.csv  -> ready for model training (03_train_model.py)

NOTE ON WHOIS: WHOIS lookups go out on port 43, not standard HTTPS, and
many networks (college wifi, sandboxed environments) block it or rate-limit
it heavily. The code below times out gracefully and fills missing values
with -1 rather than crashing the whole run. Run this on your own laptop
(not inside a locked-down sandbox) for the WHOIS fields to populate.

NOTE ON DoH: capturing *real* encrypted DoH packets off the wire needs a
lab network setup (Wireshark/tshark) which is out of scope for a 1-week
build. Instead we generate a genuine DoH query for each domain against a
public resolver (Cloudflare) and measure real response time / size /
answer-count -- this is a legitimate, defensible proxy for "DoH traffic
behavior" and is exactly the kind of simplification you should state
explicitly in your report's Methodology/Limitations section.
"""

import re
import io
import math
import time
import socket
import contextlib
import concurrent.futures as cf
from urllib.parse import urlparse

import pandas as pd
import requests
import tldextract
import whois

INPUT_CSV = "urls_dataset.csv"
OUTPUT_CSV = "features.csv"
DOH_ENDPOINT = "https://1.1.1.1/dns-query"   # Cloudflare public DoH resolver
WHOIS_TIMEOUT = 2       # seconds -- kept short since many networks block WHOIS (port 43) anyway
MAX_WORKERS = 40         # parallel requests for speed


# ----------------------------- A) Domain Intelligence: lexical -----------------------------

SUSPICIOUS_TLDS = {"xyz", "top", "zone", "gq", "tk", "ml", "cf", "ga", "work", "click", "loan"}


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


# ----------------------------- A) Domain Intelligence: WHOIS -----------------------------

def whois_features(url):
    ext = tldextract.extract(url)
    registered_domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    out = {"domain_age_days": -1, "registrar_known": 0}
    try:
        socket.setdefaulttimeout(WHOIS_TIMEOUT)
        # python-whois prints raw socket errors straight to stdout/stderr instead of
        # raising cleanly -- swallow that noise, it's expected on networks that
        # block outbound WHOIS (port 43); the -1 fallback below already handles it.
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


# ----------------------------- B) DoH Traffic-behavior features -----------------------------

def doh_features(url):
    ext = tldextract.extract(url)
    registered_domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    out = {
        "doh_response_time_ms": -1,
        "doh_response_size": -1,
        "doh_answer_count": -1,
        "doh_ttl_min": -1,
    }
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


# ----------------------------- Row-level orchestration -----------------------------

def extract_row(row):
    url, label = row["url"], row["label"]
    feats = {"url": url, "label": label}
    feats.update(lexical_features(url))
    feats.update(whois_features(url))
    feats.update(doh_features(url))
    return feats


def main():
    df = pd.read_csv(INPUT_CSV)
    print(f"Extracting features for {len(df)} URLs (parallel, {MAX_WORKERS} workers)...")

    rows = df.to_dict("records")
    results = []
    start = time.time()
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(extract_row, r) for r in rows]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            results.append(fut.result())
            if i % 50 == 0 or i == len(rows):
                elapsed = time.time() - start
                rate = i / elapsed
                eta = (len(rows) - i) / rate if rate > 0 else 0
                print(f"  {i}/{len(rows)} done  ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {OUTPUT_CSV} with shape {out_df.shape}")
    print(out_df.head())


if __name__ == "__main__":
    main()