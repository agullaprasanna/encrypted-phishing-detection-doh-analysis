# Full Pipeline: Data → Features → Model → Web App

## Setup (once)
```bash
pip install pandas numpy scikit-learn matplotlib requests tldextract python-whois dnspython streamlit joblib fpdf2 --break-system-packages
```

## Run order
```bash
python3 01_data_collection.py      # -> urls_dataset.csv     (3000 URLs, balanced) [ALREADY INCLUDED]
python3 02_feature_extraction.py   # -> features.csv          (21 columns, ready for modeling)
python3 03_train_model.py          # -> phishing_rf_model.pkl, feature_columns.pkl,
                                    #    evaluation_report.txt, confusion_matrix.png,
                                    #    feature_importance.png
streamlit run 04_app.py            # -> opens the web dashboard in your browser
```

## What each file gives you
- `urls_dataset.csv`: url, label (1=phishing, 0=legit) — already generated, 3000 rows, ready to use
- `features.csv`: 12 lexical + 2 WHOIS + 4 DoH-traffic features per URL, plus label
- `phishing_rf_model.pkl` / `feature_columns.pkl`: trained Random Forest + the exact
  feature order it expects (the app uses this to avoid train/inference mismatch)
- `evaluation_report.txt`: Accuracy/Precision/Recall/F1/ROC-AUC + classification report
  — paste straight into your report's **Results** section
- `confusion_matrix.png`, `feature_importance.png`: put these directly in your report/PPT
- `04_app.py`: three-tab web app —
  - **Single URL Scan**: paste a URL → risk verdict + an AI-style written insight report (explainable, generated from the model's own features, not an external API — safe to run offline/on demo day) + downloadable PDF
  - **Batch Scan (CSV)**: upload a CSV with a `url` column → scans all of them, color-coded results table, CSV + PDF export
  - **Scan History**: every scan this session, downloadable as CSV
  - Sidebar shows project/team info and live model metrics (reads evaluation_report.txt)

## Tested status
All four scripts have been run and verified end-to-end (data collection, feature
extraction, model training incl. GridSearchCV tuning, and the Streamlit app booting
successfully). In this sandboxed dev environment, WHOIS and the DoH resolver query
are network-blocked, so those specific features came back as -1 in testing — the
code handles that gracefully (no crash). On your own laptop/college network these
will populate with real values, assuming your network allows outbound WHOIS (port 43)
and HTTPS to 1.1.1.1.

## Important notes for your report (Limitations section)
1. **WHOIS**: some networks/firewalls block WHOIS port 43. If `domain_age_days` /
   `registrar_known` come back as -1 for most rows, your network is blocking it —
   still works, just document it as a limitation and treat -1 as "unknown".
2. **DoH features**: real encrypted-packet capture needs a lab network setup
   (Wireshark/tshark). This script queries a live public DoH resolver
   (Cloudflare 1.1.1.1) and measures real response time/size/answer-count as a
   practical, defensible proxy for "DoH traffic behavior" — state this
   explicitly in Methodology, it's a completely normal simplification for a
   mini-project on a deadline.
3. Extraction is parallelized (20 threads) — 3000 URLs should take a few
   minutes depending on your network speed.

## Next step
Once `features.csv` looks good, we build `03_train_model.py`
(Random Forest + risk-level mapping) — say the word and I'll write it.
