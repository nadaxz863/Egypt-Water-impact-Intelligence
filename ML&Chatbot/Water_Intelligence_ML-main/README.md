# Egypt Water Intelligence

Streamlit app + ML + Gemini chatbot studying how water relates to **agriculture, electricity, climate and the economy** in Egypt (2000-2023), built only on your datasets in `data/raw/`.

## What you get
- **Pages:** Overview, Water Analysis, Agriculture, Electricity, Climate & Economy, Machine Learning, Scenario Analysis, AI Chatbot, **Advanced Analysis** (English + Arabic navigation/headings; analytical text stays English).
- **Honest models** (see `reports/model_report.md`): crop yield, crop production, electricity (total, hydro). Irrigation demand and water stress are *analysis only* because the data cannot support forecasting (explained in the report and in the app).
- **Gemini chatbot** with 17 whitelisted tools (data lookup, forecasts, scenarios, model info, crop clusters, water-efficiency proxy, 2030 water-gap projection, year anomalies). It cannot run code.
- **Advanced analysis** (same data, no retraining): crop clusters + a water-efficiency *proxy* ranking, the physical water gap projected to 2030 with 80%/95% intervals backtested against persistence, and year anomalies (robust z-scores + Isolation Forest) with explanations.
- **Tests:** 95 tests across `tests/test_pipeline.py` (data, leakage, chronology, serialization, scenarios, chatbot tools, missing key, missing SQL, every Streamlit page), `tests/test_chatbot_responses.py` (empty/blocked/tool-call-only Gemini responses), `tests/test_scenario_tools.py` (the scenario tool under natural wording) and `tests/test_advanced_analysis.py` (clusters, projection, anomalies, their chatbot tools).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then put YOUR Gemini key in it (file is git-ignored)
streamlit run app.py
```
The app works without a key (the chatbot page shows how to add it). Models and processed data are already in the ZIP; the app never retrains.

To rebuild everything from the raw files: `pip install -r requirements-dev.txt && ./run_pipeline.sh` (Windows: run the commands inside the script one by one).

## Deploy on Streamlit Community Cloud
1. Push this folder to a **private** GitHub repo (`.gitignore` already excludes `secrets.toml`).
2. share.streamlit.io > New app > pick the repo, branch, main file `app.py`.
3. App settings > **Secrets**: paste
   ```toml
   GEMINI_API_KEY = "your-key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
   `gemini-2.5-flash` is limited to existing users, so a new key needs a 3.x model. The chatbot page has a **Model check** button that lists the models your key can use.
4. Deploy. `requirements.txt` pins the exact versions that were tested.

## Gemini key
Never put the key in code. Local: `.streamlit/secrets.toml` or env var `GEMINI_API_KEY`. Cloud: Secrets. The live Gemini call could not be tested during development (no key was available); the chat wiring was tested with a fake client and all tools were tested directly. First thing to do after adding your key: ask "What was Egypt's agricultural water withdrawal in 2020?" (correct answer: 61.35 billion m3, flagged as imputed).

## SQL Server (optional)
`sql/schema_from_erd.sql` reconstructs your ERD (visible columns only). To use a live DB set `SQL_CONNECTION_STRING` (needs `pip install pyodbc` and an ODBC driver; not available on Streamlit Cloud for private servers) and create the views in `sql/views_for_app.sql`. Any problem falls back to the CSVs automatically.

## Structure
```
app.py                 navigation + sidebar        pages/        the 9 pages
src/data/prep.py       audit + cleaning            src/models/   features, training, registry, report
src/analysis/          analytics, sustainability, advanced (clusters / projection / anomalies)   src/scenarios/ scenario engine
src/chatbot/           tools + Gemini session      src/database/ CSV/SQL data layer
data/raw/              your original files (never modified)   data/processed/  cleaned tables
models/                saved artifacts + metadata.json        reports/         audit, metrics, predictions, importance
```

## Important caveats
- Water withdrawals are *imputed* in 2001-2009 and 2018-2023; water stress is flat 2017-2023. Only 24 yearly points exist.
- A persistence baseline is the declared model for yield and production; ML must beat baselines in selection AND test (3% margin) to be adopted. Total electricity generation passed; hydro did not.
- Scenarios are hypothetical sensitivity runs, not causal effects. Their response is tiny for crops, and the app warns when inputs leave the observed range.
- Sustainability index is a transparent equal-weight min-max index, not an ML output.
- Advanced Analysis has no per-crop water data: the "water efficiency" ranking allocates national withdrawal by area share, so it ranks output per feddan, not water requirement (sugar cane tops the list only because it yields the most kg per feddan). The 2030 gap is a projection with wide intervals from 24 annual points, and the anomalies are a shortlist for inspection.

## Power BI Dashboard page
New sidebar page rebuilding the seven Power BI dashboards as interactive Plotly dashboards with an internal left navigation bar.
Numbers are recomputed from the project datasets and validated (`python scripts/validate_dashboard.py`, report in
`reports/dashboard_validation.md`). Details: `docs/POWER_BI_DASHBOARD.md`.
