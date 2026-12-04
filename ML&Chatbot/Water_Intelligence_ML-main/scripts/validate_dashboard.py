"""Metric validation: reference values typed from the Power BI screenshots vs values recomputed from the project datasets.
Run:  python scripts/validate_dashboard.py      -> writes reports/dashboard_validation.csv and .md ; exit code 1 on any mismatch.
The reference values live ONLY here (for validation); the dashboard itself never reads them."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.dashboard.data import build_annual, irrigated_crops, correlations, ECON_TREEMAP, TRADE_PIE
from src.dashboard.metrics import kpis, sector_shares

AG = "data/raw/Agriculture_Clean_General.csv (de-duplicated on item+element+year)"
WA = "data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated)"
EIA = "data/processed/electricity_export_generation_twh.csv (EIA)"
EC = "data/raw/Economic_Clean.csv (World Bank; de-duplicated)"
CL = "data/raw/Climate_Cleaned.csv (ERA5 t2m K -> C)"
# (dashboard, key, reference text from screenshot, source dataset, source columns, formula)
KPI_REF = [
 ("overview", "stress", "112.9", WA, "Water stress SDG 6.4.2 (%)", "value of selected/latest year (2023)"),
 ("overview", "crop", "98.3M", AG, "Production (tonnes)", "SUM(Production) over distinct crops, latest year"),
 ("overview", "elec", "213.5", EIA, "Total generation", "billion kWh, latest year"),
 ("overview", "temp", "23.0", CL, "t2m", "t2m - 273.15, latest year"),
 ("overview", "gdp", "395.9bn", EC, "GDP (current US$)", "GDP / 1e9, latest year"),
 ("water", "stress", "112.9", WA, "Water stress SDG 6.4.2 (%)", "latest year"),
 ("water", "renew", "57.5", WA, "Total renewable water resources (bcm)", "latest year"),
 ("water", "wd", "77.5", WA, "Total water withdrawal (bcm)", "latest year"),
 ("water", "pc", "502", WA, "Renewable water per capita (m3)", "latest year"),
 ("water", "dep", "98.3", "data/raw/Water_Clean.csv", "Dependency ratio (%)", "latest year (98.26)"),
 ("agriculture", "crop", "98.3M", AG, "Production", "SUM over distinct crops"),
 ("agriculture", "growth", "51.7%", AG, "Production", "crop(2023)/crop(2000) - 1"),
 ("agriculture", "farm", "61.35", WA, "Agricultural water withdrawal", "latest year"),
 ("agriculture", "prod", "1.60", AG + " + " + WA, "Production, Agricultural withdrawal", "crop tonnes / (agri withdrawal bcm x 1e6) = kg per m3"),
 ("agriculture", "dep", "98.3", "data/raw/Water_Clean.csv", "Dependency ratio (%)", "latest year"),
 ("energy", "elec", "213.46", EIA, "Total generation", "latest year"),
 ("energy", "wd", "77.50", WA, "Total water withdrawal", "latest year"),
 ("energy", "pc", "502", WA, "Renewable water per capita", "latest year"),
 ("energy", "hydro", "7.1%", EIA, "Hydroelectricity / Total generation", "hydro / total x 100"),
 ("energy", "cap", "62.5", "data/raw/Electricty_export.csv", "Capacity (million kW)", "latest year"),
 ("climate", "temp", "23.04", CL, "t2m", "t2m - 273.15, latest year"),
 ("climate", "rise", "0.69", CL, "t2m", "mean(temp, 10 yrs ending in year) - mean(temp 2000-2009)  [formula inferred]"),
 ("climate", "stress", "112.93", WA, "Water stress", "latest year"),
 ("climate", "dep", "98.3", "data/raw/Water_Clean.csv", "Dependency ratio", "latest year"),
 ("climate", "pc", "502", WA, "Renewable water per capita", "latest year"),
 ("economy", "gdp", "395.93bn", EC, "GDP (current US$)", "GDP / 1e9"),
 ("economy", "growth", "3.8%", EC, "GDP growth (annual %)", "latest year"),
 ("economy", "wd", "77.50", WA, "Total water withdrawal", "latest year"),
 ("economy", "stress", "112.93", WA, "Water stress", "latest year"),
 ("economy", "eff", "$5.11", EC + " + " + WA, "GDP, total withdrawal", "GDP / (withdrawal bcm x 1e9)"),
 ("trade", "imp", "21.3%", EC, "Imports of goods and services (% of GDP)", "latest year"),
 ("trade", "exp", "19.1%", EC, "Exports of goods and services (% of GDP)", "latest year"),
 ("trade", "net", "-2.2%", EC, "Exports - Imports (% of GDP)", "exports% - imports%"),
 ("trade", "wimp", "8.16", AG, "Wheat Import quantity (Ton)", "tonnes / 1e6"),
 ("trade", "wdep", "47.4%", AG, "Wheat Import quantity, Wheat Production", "imports / (imports + local production) x 100"),
]


def main():
    a = build_annual()
    rows = []
    for dash, key, ref, src, cols, formula in KPI_REF:
        k = next(x for x in kpis(a, dash) if x.key == key)
        rows.append(dict(level="KPI", dashboard=dash, metric=k.label, source_dataset=src, source_columns=cols, formula=formula,
                         reference=ref, recalculated=k.text, status="MATCH" if k.text == ref else "MISMATCH"))
    # chart-level numeric checks
    def add(dash, metric, src, cols, formula, ref, got, ok):
        rows.append(dict(level="CHART", dashboard=dash, metric=metric, source_dataset=src, source_columns=cols, formula=formula,
                         reference=ref, recalculated=got, status="MATCH" if ok else "MISMATCH"))
    s = sector_shares(a)
    add("water", "Sectoral share donut (Agri/Industrial/Municipal %)", WA, "agri/industrial/municipal withdrawal", "sector / sum of sectors, 2023",
        "79.16 / 6.97 / 13.87", f"{s['Agricultural']:.2f} / {s['Industrial']:.2f} / {s['Municipal']:.2f}",
        (f"{s['Agricultural']:.2f}", f"{s['Industrial']:.2f}", f"{s['Municipal']:.2f}") == ("79.16", "6.97", "13.87"))
    t = correlations(a, "agri_wd", TRADE_PIE); t = t[t > 0]; sh = (t / t.sum() * 100).round(2).tolist()
    add("trade", "Trade indicators pie (%)", EC + " + " + WA, "Merchandise trade, Imports, Exports vs agri withdrawal",
        "Pearson r with agricultural withdrawal (2000-2023); positive r's as share of their sum", "35.23 / 34.46 / 30.31",
        " / ".join(f"{x:.2f}" for x in sh), sh == [35.23, 34.46, 30.31])
    r = correlations(a, "total_wd", [k for k, _ in ECON_TREEMAP]).round(2)
    ref = {"Food production index (2014-2016 = 100)": .78, "Population, total": .76, "Electric power consumption (kWh per capita)": .70,
           "GDP (current US$)": .62, "GDP per capita (current US$)": .58, "Inflation, consumer prices (annual %)": .55,
           "Services, value added (% of GDP)": .44, "GDP growth (annual %)": .32}
    for k, v in ref.items():
        add("economy", f"Treemap r: {k}", EC + " + " + WA, k + " vs total withdrawal", "Pearson r, 2000-2023", f"{v:.2f}", f"{r[k]:.2f}", abs(r[k] - v) < 1e-9)
    c = irrigated_crops(); c = c[(c.year == 2023) & ~c.crop.str.startswith("Other")].nlargest(5, "area_feddan")
    got = [f"{n} {v/1e6:.1f}M" for n, v in zip(c.crop, c.area_feddan)]
    add("agriculture", "Top 5 irrigated crops (feddan)", "data/raw/Water_Clean.csv (de-duplicated)", "Harvested irrigated temporary crop area: <crop>",
        "top 5 crops excl. Total/Other, 2023", "Wheat 3.0M, Fodder 2.2M, Maize 2.2M, Vegetables 1.8M, Rice 1.1M", ", ".join(got),
        got == ["Wheat 3.0M", "Fodder 2.2M", "Maize 2.2M", "Vegetables 1.8M", "Rice 1.1M"])
    labels = [78, 83, 89, 95, 101, 109, 116, 125, 131, 139, 160, 157, 164, 168, 175, 186, 190, 197, 200, 196, 203, 208, 210, 213]
    gl = a.elec_total.round().astype(int).tolist()
    add("overview", "Electricity generation data labels 2000-2023 (24 values)", EIA, "Total generation", "rounded per year",
        str(labels), str(gl), gl == labels)
    d = pd.DataFrame(rows)
    out = ROOT / "reports"
    d.to_csv(out / "dashboard_validation.csv", index=False)
    n_ok = (d.status == "MATCH").sum()
    md = ["# Dashboard metric validation", "",
          f"**{n_ok} of {len(d)} checks match** the values shown in the Power BI reference images (KPI cards: {sum(d.level=='KPI')}, chart-level checks: {sum(d.level=='CHART')}).", "",
          "| Level | Dashboard | Metric | Source dataset | Source columns | Formula | Reference (image) | Recalculated | Status |", "|---|---|---|---|---|---|---|---|---|"]
    for r_ in d.itertuples():
        md.append(f"| {r_.level} | {r_.dashboard} | {r_.metric} | {r_.source_dataset} | {r_.source_columns} | {r_.formula} | {r_.reference} | {r_.recalculated} | {r_.status} |")
    (out / "dashboard_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(d[["level", "dashboard", "metric", "reference", "recalculated", "status"]].to_string())
    print(f"\n{n_ok}/{len(d)} MATCH")
    return 0 if n_ok == len(d) else 1


if __name__ == "__main__":
    sys.exit(main())
