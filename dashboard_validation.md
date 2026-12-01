# Dashboard metric validation

**47 of 47 checks match** the values shown in the Power BI reference images (KPI cards: 35, chart-level checks: 12).

| Level | Dashboard | Metric | Source dataset | Source columns | Formula | Reference (image) | Recalculated | Status |
|---|---|---|---|---|---|---|---|---|
| KPI | overview | Water Availability | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Water stress SDG 6.4.2 (%) | value of selected/latest year (2023) | 112.9 | 112.9 | MATCH |
| KPI | overview | Agricultural Output | data/raw/Agriculture_Clean_General.csv (de-duplicated on item+element+year) | Production (tonnes) | SUM(Production) over distinct crops, latest year | 98.3M | 98.3M | MATCH |
| KPI | overview | Electricity Generated | data/processed/electricity_export_generation_twh.csv (EIA) | Total generation | billion kWh, latest year | 213.5 | 213.5 | MATCH |
| KPI | overview | Climate Index | data/raw/Climate_Cleaned.csv (ERA5 t2m K -> C) | t2m | t2m - 273.15, latest year | 23.0 | 23.0 | MATCH |
| KPI | overview | Economic Impact | data/raw/Economic_Clean.csv (World Bank; de-duplicated) | GDP (current US$) | GDP / 1e9, latest year | 395.9bn | 395.9bn | MATCH |
| KPI | water | Water Stress | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Water stress SDG 6.4.2 (%) | latest year | 112.9 | 112.9 | MATCH |
| KPI | water | Renewable water bn m³ | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Total renewable water resources (bcm) | latest year | 57.5 | 57.5 | MATCH |
| KPI | water | Water withdrawal bn m³ | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Total water withdrawal (bcm) | latest year | 77.5 | 77.5 | MATCH |
| KPI | water | Renewable per capita | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Renewable water per capita (m3) | latest year | 502 | 502 | MATCH |
| KPI | water | Dependency ratio (%) | data/raw/Water_Clean.csv | Dependency ratio (%) | latest year (98.26) | 98.3 | 98.3 | MATCH |
| KPI | agriculture | Crop Output (tonnes) | data/raw/Agriculture_Clean_General.csv (de-duplicated on item+element+year) | Production | SUM over distinct crops | 98.3M | 98.3M | MATCH |
| KPI | agriculture | Output Growth Since 2000 | data/raw/Agriculture_Clean_General.csv (de-duplicated on item+element+year) | Production | crop(2023)/crop(2000) - 1 | 51.7% | 51.7% | MATCH |
| KPI | agriculture | Farm Water (bn m³) | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Agricultural water withdrawal | latest year | 61.35 | 61.35 | MATCH |
| KPI | agriculture | Output per m³ (kg) | data/raw/Agriculture_Clean_General.csv (de-duplicated on item+element+year) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Production, Agricultural withdrawal | crop tonnes / (agri withdrawal bcm x 1e6) = kg per m3 | 1.60 | 1.60 | MATCH |
| KPI | agriculture | Water From Abroad (%) | data/raw/Water_Clean.csv | Dependency ratio (%) | latest year | 98.3 | 98.3 | MATCH |
| KPI | energy | Electricity (bn kWh) | data/processed/electricity_export_generation_twh.csv (EIA) | Total generation | latest year | 213.46 | 213.46 | MATCH |
| KPI | energy | Water Withdrawn (bn m³) | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Total water withdrawal | latest year | 77.50 | 77.50 | MATCH |
| KPI | energy | Water per Person (m³) | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Renewable water per capita | latest year | 502 | 502 | MATCH |
| KPI | energy | Hydro Share (%) | data/processed/electricity_export_generation_twh.csv (EIA) | Hydroelectricity / Total generation | hydro / total x 100 | 7.1% | 7.1% | MATCH |
| KPI | energy | Capacity (million kW) | data/raw/Electricty_export.csv | Capacity (million kW) | latest year | 62.5 | 62.5 | MATCH |
| KPI | climate | Avg. Temperature | data/raw/Climate_Cleaned.csv (ERA5 t2m K -> C) | t2m | t2m - 273.15, latest year | 23.04 | 23.04 | MATCH |
| KPI | climate | Temperature Rise | data/raw/Climate_Cleaned.csv (ERA5 t2m K -> C) | t2m | mean(temp, 10 yrs ending in year) - mean(temp 2000-2009)  [formula inferred] | 0.69 | 0.69 | MATCH |
| KPI | climate | Water Stress | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Water stress | latest year | 112.93 | 112.93 | MATCH |
| KPI | climate | Water Dependency | data/raw/Water_Clean.csv | Dependency ratio | latest year | 98.3 | 98.3 | MATCH |
| KPI | climate | Water per Capita | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Renewable water per capita | latest year | 502 | 502 | MATCH |
| KPI | economy | GDP (current US$) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) | GDP (current US$) | GDP / 1e9 | 395.93bn | 395.93bn | MATCH |
| KPI | economy | GDP Growth (annual %) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) | GDP growth (annual %) | latest year | 3.8% | 3.8% | MATCH |
| KPI | economy | Water Withdrawal (billion m³) | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Total water withdrawal | latest year | 77.50 | 77.50 | MATCH |
| KPI | economy | Water Stress – SDG 6.4.2 (%) | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Water stress | latest year | 112.93 | 112.93 | MATCH |
| KPI | economy | GDP per m³ of Water | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | GDP, total withdrawal | GDP / (withdrawal bcm x 1e9) | $5.11 | $5.11 | MATCH |
| KPI | trade | Imports (% of GDP) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) | Imports of goods and services (% of GDP) | latest year | 21.3% | 21.3% | MATCH |
| KPI | trade | Exports (% of GDP) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) | Exports of goods and services (% of GDP) | latest year | 19.1% | 19.1% | MATCH |
| KPI | trade | Net Trade Balance | data/raw/Economic_Clean.csv (World Bank; de-duplicated) | Exports - Imports (% of GDP) | exports% - imports% | -2.2% | -2.2% | MATCH |
| KPI | trade | Wheat Imports (million tonnes) | data/raw/Agriculture_Clean_General.csv (de-duplicated on item+element+year) | Wheat Import quantity (Ton) | tonnes / 1e6 | 8.16 | 8.16 | MATCH |
| KPI | trade | Wheat Import Dependency (%) | data/raw/Agriculture_Clean_General.csv (de-duplicated on item+element+year) | Wheat Import quantity, Wheat Production | imports / (imports + local production) x 100 | 47.4% | 47.4% | MATCH |
| CHART | water | Sectoral share donut (Agri/Industrial/Municipal %) | data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | agri/industrial/municipal withdrawal | sector / sum of sectors, 2023 | 79.16 / 6.97 / 13.87 | 79.16 / 6.97 / 13.87 | MATCH |
| CHART | trade | Trade indicators pie (%) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Merchandise trade, Imports, Exports vs agri withdrawal | Pearson r with agricultural withdrawal (2000-2023); positive r's as share of their sum | 35.23 / 34.46 / 30.31 | 35.23 / 34.46 / 30.31 | MATCH |
| CHART | economy | Treemap r: Food production index (2014-2016 = 100) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Food production index (2014-2016 = 100) vs total withdrawal | Pearson r, 2000-2023 | 0.78 | 0.78 | MATCH |
| CHART | economy | Treemap r: Population, total | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Population, total vs total withdrawal | Pearson r, 2000-2023 | 0.76 | 0.76 | MATCH |
| CHART | economy | Treemap r: Electric power consumption (kWh per capita) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Electric power consumption (kWh per capita) vs total withdrawal | Pearson r, 2000-2023 | 0.70 | 0.70 | MATCH |
| CHART | economy | Treemap r: GDP (current US$) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | GDP (current US$) vs total withdrawal | Pearson r, 2000-2023 | 0.62 | 0.62 | MATCH |
| CHART | economy | Treemap r: GDP per capita (current US$) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | GDP per capita (current US$) vs total withdrawal | Pearson r, 2000-2023 | 0.58 | 0.58 | MATCH |
| CHART | economy | Treemap r: Inflation, consumer prices (annual %) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Inflation, consumer prices (annual %) vs total withdrawal | Pearson r, 2000-2023 | 0.55 | 0.55 | MATCH |
| CHART | economy | Treemap r: Services, value added (% of GDP) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | Services, value added (% of GDP) vs total withdrawal | Pearson r, 2000-2023 | 0.44 | 0.44 | MATCH |
| CHART | economy | Treemap r: GDP growth (annual %) | data/raw/Economic_Clean.csv (World Bank; de-duplicated) + data/raw/Water_Clean.csv -> processed/annual_master.csv (de-duplicated) | GDP growth (annual %) vs total withdrawal | Pearson r, 2000-2023 | 0.32 | 0.32 | MATCH |
| CHART | agriculture | Top 5 irrigated crops (feddan) | data/raw/Water_Clean.csv (de-duplicated) | Harvested irrigated temporary crop area: <crop> | top 5 crops excl. Total/Other, 2023 | Wheat 3.0M, Fodder 2.2M, Maize 2.2M, Vegetables 1.8M, Rice 1.1M | Wheat 3.0M, Fodder 2.2M, Maize 2.2M, Vegetables 1.8M, Rice 1.1M | MATCH |
| CHART | overview | Electricity generation data labels 2000-2023 (24 values) | data/processed/electricity_export_generation_twh.csv (EIA) | Total generation | rounded per year | [78, 83, 89, 95, 101, 109, 116, 125, 131, 139, 160, 157, 164, 168, 175, 186, 190, 197, 200, 196, 203, 208, 210, 213] | [78, 83, 89, 95, 101, 109, 116, 125, 131, 139, 160, 157, 164, 168, 175, 186, 190, 197, 200, 196, 203, 208, 210, 213] | MATCH |
