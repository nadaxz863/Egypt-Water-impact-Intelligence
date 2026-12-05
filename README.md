# 🇪🇬 Egypt Water & Economic Intelligence

### End-to-End Data Analytics & AI Project

<p align="center">
  <b>Turning Data into Insights for a Better Understanding of Egypt's Water and Economic Future.</b>
</p>

---

##  Overview

**Egypt Water & Economic Intelligence** is an end-to-end data intelligence system designed to analyze the relationships between water resources, agriculture, energy, climate, and economic indicators in Egypt.

The project integrates data analytics, database management, machine learning, and artificial intelligence to transform raw data into meaningful insights and interactive solutions.

By combining multiple datasets into a unified analytical environment, the system enables users to explore historical trends, investigate cross-domain relationships, monitor Key Performance Indicators (KPIs), and gain insights into how different sectors interact and influence water resources and economic activities in Egypt.

The project combines **Python, SQL, Power BI, Machine Learning, AI, and Streamlit** to deliver a complete data workflow, from raw data preparation to interactive dashboards and an AI-powered web application.

---

##  Live Application

Explore the interactive application:

<p align="center">
  <a href="https://ctqdgkttgo4lrhanzvhgaz.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit">
  </a>
</p>

**[Open Egypt Water Intelligence Application](https://ctqdgkttgo4lrhanzvhgaz.streamlit.app/)**

---

##  Project Objectives

- Analyze Egypt's water resources, availability, consumption, and withdrawal patterns.
- Explore the relationship between water resources and agricultural production.
- Investigate how energy and climate indicators relate to water resources.
- Understand connections between water, agriculture, and economic performance.
- Identify historical trends and patterns across different sectors.
- Develop interactive dashboards to support data-driven decision-making.
- Apply Machine Learning techniques for predictive analysis.
- Provide an AI-powered chatbot for interacting with project-related information.
- Explore hypothetical scenarios through model-based estimates.

---

##  Main Data Domains

| Domain | Key Indicators |
|---|---|
|  Water | Water Availability, Water Withdrawal, Renewable Water Resources, Water Stress, Water Consumption |
|  Agriculture | Crop Production, Harvested Area, Crop Yield, Agricultural Trends |
|  Energy | Electricity Generation, Electricity Consumption, Renewable Energy |
|  Climate | Temperature, Rainfall, Drought Indicators |
|  Economy | GDP, GDP per Capita, Inflation, Agriculture's Contribution to GDP |
|  Business | Business Activity, Enterprise Indicators, Economic Constraints |

---

##  Tools & Technologies

| Technology | Purpose |
|---|---|
| Python | Data Cleaning, Preprocessing, EDA, and Machine Learning |
| Pandas & NumPy | Data Processing and Numerical Analysis |
| Matplotlib | Data Visualization |
| SQL | Database Management and Data Modeling |
| Power BI | Data Analysis and Interactive Dashboards |
| DAX | Analytical Measures and Calculations |
| Machine Learning | Predictive Modeling and Forecasting |
| AI Chatbot | Interactive Exploration of Project Information |
| Streamlit | Interactive Web Application Development and Deployment |
| Jupyter Notebook | Data Cleaning and Analysis |
| Git & GitHub | Version Control and Team Collaboration |

---

##  Project Workflow

The project follows an end-to-end data analytics workflow:

```text
Raw Data Collection
        |
        ▼
Data Cleaning & Preprocessing
        |
        ▼
SQL Database & Data Modeling
        |
        ▼
Exploratory Data Analysis (EDA)
        |
        ▼
Cross-Domain Data Analysis
        |
        ▼
Power BI Dashboards
        |
        ▼
Machine Learning Models
        |
        ▼
AI Chatbot Integration
        |
        ▼
Streamlit Web Application
        |
        ▼
Deployment & Interactive Insights
```

### Workflow Description

1. **Data Collection:** Collect datasets from reliable public sources.
2. **Data Cleaning & Preprocessing:** Use Python and Pandas to handle missing values, duplicates, inconsistent formats, and data quality issues.
3. **SQL & Data Modeling:** Transfer prepared datasets into SQL and organize them through structured database modeling.
4. **Exploratory Data Analysis:** Analyze patterns, trends, and relationships using Python.
5. **Data Visualization:** Develop interactive Power BI dashboards using DAX measures and visualizations.
6. **Machine Learning:** Build and evaluate predictive models using Python.
7. **AI Chatbot:** Integrate an AI-powered chatbot to help users explore project-related information.
8. **Deployment:** Connect project components through a Streamlit web application.

---

##  Power BI Dashboard

The project includes a unified interactive Power BI report designed to provide insights across different domains.

### Dashboard Pages

| Dashboard Page | Description |
|---|---|
| Executive Overview | High-level summary of the main project indicators and cross-domain insights. |
| Water Analysis | Water resources, availability, withdrawal, and consumption. |
| Agriculture Analysis | Crop production, harvested area, and yield trends. |
| Energy Analysis | Electricity generation, consumption, and renewable energy. |
| Climate Analysis | Temperature, rainfall, and climate trends. |
| Economy Analysis | Economic indicators and their relationships with other domains. |

---

##  AI & Machine Learning

### Machine Learning

Machine Learning techniques are used to build and evaluate predictive models for selected indicators, depending on data availability and model performance.

Potential forecasting areas include:

- Water Availability and Demand.
- Agricultural Production.
- Electricity Demand.
- Selected Economic Indicators.

### AI Chatbot

An AI-powered conversational interface designed to provide users with an interactive way to explore project-related information and analytical results.

Example questions:

- What are the main trends in Egypt's water withdrawal?
- Which crops have the highest production?
- How has crop yield changed over time?
- How are water resources related to agricultural production?

### Scenario Simulator

A scenario-based component designed to explore hypothetical changes, such as a 10% decrease in water availability, and examine model-based estimates under clearly defined assumptions.

---

##  Database Design

SQL is used to organize and integrate datasets across the different analytical domains.

The database design focuses on establishing appropriate relationships between tables to support efficient querying and cross-domain analysis.

### Database Files

- `sql_script.sql` – SQL script for database creation and development.
- `ERD.png` – Database Entity Relationship Diagram.
- `ERD_Style.png` – Styled version of the database design.

---

##  Repository Structure

The repository is organized into dedicated folders to maintain a clear and structured workflow.

```text
Egypt-Water-impact-Intelligence/
│
├── Data_Cleaned/
│   ├── Agriculture_Clean_General.csv
│   ├── Climate_Cleaned.csv
│   ├── Economic_Clean.csv
│   ├── Electricity_export.csv
│   └── Water_Clean.csv
│
├── Database/
│   ├── ERD.png
│   ├── ERD_Style.png
│   └── sql_script.sql
│
├── Documentation_1-3/
│   └── Project_Documentation.pdf
│
├── Egypt_Water_Intelligence_Dashboard/
│   └── Power BI Dashboard Files
│
├── Runway_RowData/
│   ├── AGRICULTURE/
│   ├── Electricity/
│   ├── climate/
│   ├── water/
│   └── ECONOMIC_FILTERED.xlsx
│
├── System_Analysis_and_Design/
│   └── System Analysis & Design Documentation
│
├── Data_Cleaning.ipynb
│
└── Water_Intelligence_ML-main.zip
```

### Folder Description

| Folder / File | Description |
|---|---|
| `Data_Cleaned` | Contains cleaned datasets for water, agriculture, climate, electricity, and economy. |
| `Database` | Contains SQL scripts and ERD diagrams for database design. |
| `Documentation_1-3` | Contains project planning, literature review, and requirements documentation. |
| `Egypt_Water_Intelligence_Dashboard` | Contains Power BI dashboard files. |
| `Runway_RowData` | Stores the original collected datasets organized by domain. |
| `System_Analysis_and_Design` | Contains system analysis, architecture, and design documentation. |
| `Data_Cleaning.ipynb` | Jupyter Notebook documenting the data cleaning process. |
| `Water_Intelligence_ML-main.zip` | Contains the Machine Learning project files. |

---

## Data Sources

The project initially considers reliable public data sources, including:

- **AQUASTAT:** Water resources and water-use indicators.
- **FAOSTAT:** Agricultural production, harvested area, and crop yield.

Additional datasets for energy, climate, economy, and business are selected based on reliability, historical coverage, data quality, and analytical suitability.

---

##  Key Analytical Areas

The project focuses on answering important analytical questions:

- How has water availability changed over the years?
- How does agricultural production relate to water consumption?
- What are the relationships between climate conditions and water resources?
- How do electricity generation and energy trends relate to water?
- How are water resources connected to economic indicators?
- Which domains show the strongest statistical relationships with water-related indicators?

The analysis distinguishes between statistical relationships and causal effects to avoid unsupported conclusions.

---

##  Team Members

This project was developed collaboratively by:

- Aya Khaled
- Nada Ayman
- Nada Elsayed
- Niera Elshamy
- Duha Kamal
- Rahma Abdelmuhaymin


**Supervisor:** Eng. Maged Magdy

---

##  Project Information

- **Program:** Digital Egypt Pioneers Initiative (DEPI)
- **Project Type:** Graduation Project
- **Domain:** Data Analytics, Business Intelligence & Machine Learning
- **Repository:** [Egypt Water & Economic Intelligence](https://github.com/nadaxz863/Egypt-Water-impact-Intelligence)
- **Live Application:** [Streamlit Application](https://egypt-water-intelligence-ats2wb5pt32t4lfvlifaew.streamlit.app/)

---

<p align="center">
  <b>🇪🇬 Turning Data into Insights for a Sustainable Future.</b>
</p>
