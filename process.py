import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import csv  # For quoting help

# Load (your fixed params—working!)
df = pd.read_csv(
    r'Bicycle_Thefts_Open_Data_3945305316907060423.csv',
    engine='python',
    sep='\t',  # Tab-separated
    quotechar='"',
    quoting=csv.QUOTE_MINIMAL,
    encoding='cp1252',  # Windows chars
    on_bad_lines='skip'  # Skip bad lines
)

# First look
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())

# Updated Column descriptions (matched to YOUR dataset)
columns_desc = {
    'OBJECTID': 'Row ID',
    'EVENT_UNIQUE_ID': 'Unique event ID',
    'PRIMARY_OFFENCE': 'Offence type (e.g., B&E)',
    'OCC_DATE': 'Occurrence date/time',
    'OCC_YEAR': 'Year occurred',
    'OCC_MONTH': 'Month name',
    'OCC_DOW': 'Day of week',
    'OCC_DAY': 'Day of month',
    'OCC_DOY': 'Day of year',
    'OCC_HOUR': 'Hour occurred (1-24)',
    'REPORT_DATE': 'Report date/time',
    'REPORT_YEAR': 'Year reported',
    'REPORT_MONTH': 'Report month',
    'REPORT_DOW': 'Report day of week',
    'REPORT_DAY': 'Report day',
    'REPORT_DOY': 'Report day of year',
    'REPORT_HOUR': 'Hour reported',
    'DIVISION': 'Police division (e.g., D14)',
    'LOCATION_TYPE': 'Location (e.g., Other)',
    'PREMISES_TYPE': 'Premises (e.g., Commercial)',
    'BIKE_MAKE': 'Brand (e.g., FELT)',
    'BIKE_MODEL': 'Model (e.g., F59)',
    'BIKE_TYPE': 'Type (e.g., RC)',
    'BIKE_SPEED': 'Speeds (e.g., 21)',
    'BIKE_COLOUR': 'Color (e.g., SILRED)',
    'BIKE_COST': 'Cost ($)',
    'STATUS': 'STOLEN/RECOVERED/FND? (target)',
    'HOOD_158': 'Hood ID 158',
    'NEIGHBOURHOOD_158': 'Neighborhood 158',
    'HOOD_140': 'Hood ID 140',
    'NEIGHBOURHOOD_140': 'Neighborhood 140',
    'LONG_WGS84': 'Longitude',
    'LAT_WGS84': 'Latitude',
    'x': 'X coord',
    'y': 'Y coord'
}

for col, desc in columns_desc.items():
    if col in df.columns:
        print(f"{col}: {desc} | Unique values: {df[col].nunique()} | Missing: {df[col].isnull().sum()}")
    else:
        print(f"{col}: Not in data")

# Means/averages (numeric only)
print("Means:\n", df.select_dtypes(include=[np.number]).mean())

# Correlations (only numeric)
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 0:
    corr = df[numeric_cols].corr()
    print("Correlations:\n", corr)
    # Plot correlation heatmap
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.title('Numeric Features Correlation')
    plt.show()
else:
    print("No numeric columns—skipping corr.")

# Missing %
missing = df.isnull().sum() / len(df) * 100
print("Missing %:\n", missing[missing > 0].sort_values(ascending=False))

# Visualize missing
plt.figure(figsize=(12,8))  # Wider for 35 cols
sns.heatmap(df.isnull(), cbar=True, yticklabels=False, cmap='viridis')
plt.title('Missing Data Heatmap')
plt.show()

# 1. Target distribution (imbalanced?)
if 'STATUS' in df.columns:
    print("STATUS uniques:", df['STATUS'].unique())  # Check the 3 values
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='STATUS')
    plt.title('Stolen vs Recovered vs Other')
    plt.show()

# 2. Cost distribution (CORRECTED: BIKE_COST)
if 'BIKE_COST' in df.columns:
    df['BIKE_COST'].hist(bins=20, figsize=(8,4))
    plt.title('Bike Cost Distribution')
    plt.xlabel('Cost ($)')
    plt.show()
else:
    print("BIKE_COST not found—skipping.")

# 3. Theft by hour (CORRECTED: OCC_HOUR)
if 'OCC_HOUR' in df.columns:
    plt.figure(figsize=(10,4))
    sns.countplot(data=df, x='OCC_HOUR')
    plt.title('Thefts by Hour')
    plt.xticks(rotation=45)
    plt.show()
else:
    print("OCC_HOUR not found—skipping.")

# 4. By neighborhood (top 10)
if 'NEIGHBOURHOOD_158' in df.columns:
    top_hoods = df['NEIGHBOURHOOD_158'].value_counts().head(10)
    plt.figure(figsize=(10,6))
    top_hoods.plot(kind='bar')
    plt.title('Top 10 Neighborhoods for Thefts')
    plt.xticks(rotation=45)
    plt.show()
else:
    print("NEIGHBOURHOOD_158 not found—skipping.")

# 5. Boxplot: Cost by Status (CORRECTED)
if 'BIKE_COST' in df.columns and 'STATUS' in df.columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(data=df, x='STATUS', y='BIKE_COST')
    plt.title('Cost by Recovery Status')
    plt.show()
else:
    print("BIKE_COST or STATUS missing—skipping.")

# 6. Pairplot for numeric (sample 1000 rows; add STATUS if possible)
if len(numeric_cols) > 1:
    sample_size = min(1000, len(df[numeric_cols].dropna()))
    if sample_size > 0:
        sample_df = df[numeric_cols].dropna().sample(n=sample_size)
        # Add STATUS for hue if categorical
        if 'STATUS' in df.columns:
            sample_df = sample_df.copy()
            sample_df['STATUS'] = df.loc[sample_df.index, 'STATUS']
        sns.pairplot(sample_df, hue='STATUS' if 'STATUS' in sample_df.columns else None)
        plt.show()
    else:
        print("No samples for pairplot.")
else:
    print("Insufficient numeric cols for pairplot.")

# Bonus: Date parsing preview
if 'OCC_DATE' in df.columns:
    df['OCC_DATE_parsed'] = pd.to_datetime(df['OCC_DATE'], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
if 'REPORT_DATE' in df.columns:
    df['REPORT_DATE_parsed'] = pd.to_datetime(df['REPORT_DATE'], format='%m/%d/%y %I:%M', errors='coerce')
if all(col in df for col in ['OCC_DATE_parsed', 'REPORT_DATE_parsed']):
    df['DAYS_DELAY'] = (df['REPORT_DATE_parsed'] - df['OCC_DATE_parsed']).dt.days.clip(lower=0)
    print("Parsed OCC_DATE sample:\n", df['OCC_DATE_parsed'].head())
    print("Report delay sample (days):", df['DAYS_DELAY'].head())
    print("Delay stats: mean", df['DAYS_DELAY'].mean(), "max", df['DAYS_DELAY'].max())

# Save cleaned for later
df.to_csv('bicycle_thefts_cleaned.csv', index=False, encoding='utf-8', sep=',')
print("Saved cleaned CSV!")