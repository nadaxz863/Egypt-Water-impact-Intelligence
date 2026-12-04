-- Star schema reconstructed from the ERD image you provided (assets/erd_reference.jpg).
-- Only the columns visible in the diagram are listed; columns hidden by the diagram's scroll bars are marked TODO.
-- Review against your real database before use. The app does NOT require this database (it falls back to the CSVs).
CREATE TABLE Dim_Year (Year INT PRIMARY KEY);
CREATE TABLE Dim_Element (Element_Code INT PRIMARY KEY, Element NVARCHAR(100), Unit NVARCHAR(50));
CREATE TABLE Dim_Flag (Flag_Key INT PRIMARY KEY, Flag NVARCHAR(10), Flag_Description NVARCHAR(200));
CREATE TABLE Dim_Item (Item_Code_CPC FLOAT PRIMARY KEY, Item NVARCHAR(300) /* , Domain_Code ... TODO */);
CREATE TABLE Dim_Indicator (Indicator_Key INT PRIMARY KEY, Indicator_Code NVARCHAR(100), Indicator_Name NVARCHAR(400) /* TODO more columns */);

CREATE TABLE Fact_Agriculture (Fact_Agri_ID INT PRIMARY KEY, Year INT REFERENCES Dim_Year(Year), Item_Code_CPC FLOAT REFERENCES Dim_Item(Item_Code_CPC),
  Element_Code INT REFERENCES Dim_Element(Element_Code), Flag_Key INT REFERENCES Dim_Flag(Flag_Key) /* , Area_Code, Value ... TODO */);
CREATE TABLE Fact_Water (Fact_Water_ID INT PRIMARY KEY, Year INT REFERENCES Dim_Year(Year), Indicator_Key INT REFERENCES Dim_Indicator(Indicator_Key),
  m49 INT, Area NVARCHAR(50) /* , Value, Unit, Symbol ... TODO */);
CREATE TABLE Fact_Climate (Fact_Climate_ID INT PRIMARY KEY, Year INT REFERENCES Dim_Year(Year), Indicator_Key INT REFERENCES Dim_Indicator(Indicator_Key), Value FLOAT);
CREATE TABLE Fact_Economic (Fact_Econ_ID INT PRIMARY KEY, Year INT REFERENCES Dim_Year(Year), Indicator_Key INT REFERENCES Dim_Indicator(Indicator_Key),
  Country_Name NVARCHAR(100), Country_Code NVARCHAR(10), Category NVARCHAR(50) /* , Value ... TODO */);
CREATE TABLE Fact_Electricity_Export (Fact_Elec_Export_ID INT PRIMARY KEY, Year INT REFERENCES Dim_Year(Year), Indicator_Key INT REFERENCES Dim_Indicator(Indicator_Key),
  Level_Indicator NVARCHAR(30), Value FLOAT);
-- Note: Ember electricity-sources and the ERA5 wide climate table have no tables in the ERD; the app reads them from CSV.
