# Power BI Dashboard page - change summary, validation and deployment

## What was added
| Path | Purpose |
|---|---|
| `pages/10_Power_BI_Dashboard.py` | New page, registered in `app.py` as **Power BI Dashboard** (icon 📊), last item of the existing sidebar |
| `src/dashboard/theme.py` | Palette and nav definition sampled from the dashboard images |
| `src/dashboard/data.py` | Data layer (pure pandas): reads the SQL-derived CSVs, **de-duplicates** FAOSTAT/AQUASTAT rows, builds one annual table |
| `src/dashboard/metrics.py` | KPI definitions (35 cards, 7 dashboards) + year-slicer semantics |
| `src/dashboard/figures.py` | 30 Plotly visuals, one per Power BI visual |
| `src/dashboard/views.py` | Header, internal left navigation, KPI cards, chart cards, slicer, click-to-select |
| `scripts/validate_dashboard.py` | Reference-vs-recalculated validation -> `reports/dashboard_validation.{csv,md}` |
| `tests/test_dashboard_metrics.py` | Reconciliation tests + page/navigation smoke test |

Changed (appearance only, no analytical logic): `src/config.py` (colour constants), `src/visualization/ui.py` (global CSS: palette, typography,
sidebar), `.streamlit/config.toml` (theme), hard-coded hex colours in `pages/2,5,6,8` replaced by the new palette. No files deleted; models,
chatbot, calculations and datasets untouched.

## Behaviour
* Internal left navigation (Overview, Water, Agriculture, Energy, Climate, Economy, Trade, AI & Insights) uses buttons with `on_click` callbacks and
  `st.session_state`, so switching dashboards does not reset the year filter; the active button is gold like the original.
* **Year slicer** (top right, "All" by default): KPI cards show the chosen year ("All" = latest year 2023, exactly as the Power BI report does);
  charts keep the full series and mark the year with a gold band. Clicking a bar on one of 10 bar charts selects that year (cross-filter).
* Tooltips, legend toggling, zoom/pan are native Plotly. Correlation visuals (treemap, pie) always use all years.

## Running locally
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
python scripts/validate_dashboard.py                  # 47/47 checks must MATCH
pip install -r requirements-dev.txt && pytest -q      # full suite incl. new tests
```
## Streamlit Community Cloud
Push the project to the GitHub repo (the same one the app is deployed from), keep `app.py` as main file and `requirements.txt` unchanged (no new
dependencies). The app redeploys automatically. All paths are relative to the project root (`src/config.py`).
