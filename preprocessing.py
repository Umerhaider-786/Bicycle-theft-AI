import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import numpy as np
from dateutil import parser  # For fuzzy date parsing

# Month name to number map for fallback
month_map = {
    'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
    'July': 7, 'August': 8, 'September': 9, 'October': 10, 'November': 11, 'December': 12
}

# Load cleaned CSV
df = pd.read_csv(r'bicycle_thefts_cleaned.csv')

# Debug: Samples
print("Loaded columns:", df.columns.tolist()[:10])
print("OCC_DATE sample (first 3):", df['OCC_DATE'].head(3).tolist() if 'OCC_DATE' in df.columns else "No OCC_DATE")
if 'REPORT_DATE' in df.columns:
    print("REPORT_DATE sample (first 3):", df['REPORT_DATE'].head(3).tolist())

# 2.1 Filter to 2014-2018
if 'OCC_YEAR' in df.columns:
    df = df[(df['OCC_YEAR'] >= 2014) & (df['OCC_YEAR'] <= 2018)]
    print("Filtered shape:", df.shape)

# 2.2 Handle Dates (enhanced fuzzy parsing)
def fuzzy_parse_date(date_str):
    if pd.isna(date_str):
        return pd.NaT
    try:
        cleaned = str(date_str).strip().replace('"', '').replace("'", "").replace('\\', '')  # Extra clean for escapes
        return parser.parse(cleaned, fuzzy=True)
    except Exception as e:
        return pd.NaT  # Silent fail

# Apply parsing
if 'OCC_DATE' in df.columns and 'OCC_DATE_parsed' not in df.columns:
    df['OCC_DATE_parsed'] = df['OCC_DATE'].apply(fuzzy_parse_date)
    df['OCC_DATE_parsed'] = pd.to_datetime(df['OCC_DATE_parsed'], errors='coerce')
if 'REPORT_DATE' in df.columns and 'REPORT_DATE_parsed' not in df.columns:
    df['REPORT_DATE_parsed'] = df['REPORT_DATE'].apply(fuzzy_parse_date)
    df['REPORT_DATE_parsed'] = pd.to_datetime(df['REPORT_DATE_parsed'], errors='coerce')

# Debug dates + bad examples
if 'OCC_DATE_parsed' in df.columns:
    print("OCC_DATE_parsed dtype:", df['OCC_DATE_parsed'].dtype)
    print("OCC_DATE_parsed sample (first 3):", df['OCC_DATE_parsed'].head(3).tolist())
    print("NaT count in OCC_DATE_parsed:", df['OCC_DATE_parsed'].isna().sum())
    # Bad examples
    bad_occ = df[df['OCC_DATE_parsed'].isna()]['OCC_DATE'].head(5).tolist()
    print("Bad OCC dates (first 5):", bad_occ)
if 'REPORT_DATE_parsed' in df.columns:
    print("REPORT_DATE_parsed dtype:", df['REPORT_DATE_parsed'].dtype)
    print("NaT count in REPORT_DATE_parsed:", df['REPORT_DATE_parsed'].isna().sum())
    bad_rep = df[df['REPORT_DATE_parsed'].isna()]['REPORT_DATE'].head(5).tolist()
    print("Bad REP dates (first 5):", bad_rep)

# Extract features if possible; fallback otherwise
success_rate = (df['OCC_DATE_parsed'].notna().sum() / len(df)) if 'OCC_DATE_parsed' in df else 0
if ('OCC_DATE_parsed' in df.columns and pd.api.types.is_datetime64_any_dtype(df['OCC_DATE_parsed']) and success_rate > 0.5):
    df['DAYS_DELAY'] = (df['REPORT_DATE_parsed'] - df['OCC_DATE_parsed']).dt.days.clip(lower=0).fillna(0)
    df['OCC_MONTH_NUM'] = df['OCC_DATE_parsed'].dt.month.fillna(6)
    df['OCC_DAYOFWEEK'] = df['OCC_DATE_parsed'].dt.dayofweek.fillna(3)
    print("Date features extracted successfully.")
else:
    print("Warning: Insufficient valid dates—using fallbacks.")
    df['DAYS_DELAY'] = 0
    if 'OCC_MONTH' in df.columns:
        # Convert month names to numbers
        df['OCC_MONTH_NUM'] = df['OCC_MONTH'].map(month_map).fillna(6)
    else:
        df['OCC_MONTH_NUM'] = 6
    df['OCC_DAYOFWEEK'] = 3  # Neutral

# Drop useless cols
drop_cols = ['OBJECTID', 'EVENT_UNIQUE_ID', 'OCC_DATE', 'REPORT_DATE', 'OCC_DATE_parsed',
             'REPORT_DATE_parsed', 'LONG_WGS84', 'LAT_WGS84', 'x', 'y', 'OCC_MONTH', 'REPORT_MONTH',
             'OCC_DOW', 'REPORT_DOW', 'OCC_DOY', 'REPORT_DOY', 'OCC_DAY', 'REPORT_DAY']
df.drop([col for col in drop_cols if col in df.columns], axis=1, inplace=True)

# 2.3 Handle Missing
num_cols = ['BIKE_COST', 'OCC_HOUR', 'REPORT_HOUR', 'BIKE_SPEED', 'DAYS_DELAY', 'OCC_MONTH_NUM', 'OCC_DAYOFWEEK']
for col in num_cols:
    if col in df.columns:
        # Force numeric + impute
        df[col] = pd.to_numeric(df[col], errors='coerce')
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

cat_cols = ['PRIMARY_OFFENCE', 'DIVISION', 'LOCATION_TYPE', 'PREMISES_TYPE', 'BIKE_MAKE', 'BIKE_MODEL', 
            'BIKE_TYPE', 'BIKE_COLOUR', 'STATUS', 'NEIGHBOURHOOD_158', 'NEIGHBOURHOOD_140', 
            'HOOD_158', 'HOOD_140']
for col in cat_cols:
    if col in df.columns:
        mode_val = df[col].mode()
        df[col] = df[col].fillna(mode_val[0] if not mode_val.empty else 'Unknown')

df.dropna(inplace=True)
print("After cleaning:", df.shape)

# 2.4 Categorical Encoding
le = LabelEncoder()
for col in cat_cols:
    if col in df.columns and col != 'STATUS':
        df[col] = le.fit_transform(df[col].astype(str))

# Target: Binary
if 'STATUS' in df.columns and df['STATUS'].dtype == 'object':
    df['STATUS'] = df['STATUS'].map({'STOLEN': 0, 'RECOVERED': 1}).fillna(0)

# 2.5 Normalization (now safe—nums are numeric)
scaler = StandardScaler()
num_cols_present = [col for col in num_cols if col in df.columns]
if num_cols_present:
    df[num_cols_present] = scaler.fit_transform(df[num_cols_present])
    print("Sample scaled num (first row):", df[num_cols_present].iloc[0].tolist()[:3])  # Debug: Expect floats, possibly negative

# 2.6 Train/Test Split
if 'STATUS' in df.columns and df['STATUS'].nunique() == 2:
    X = df.drop('STATUS', axis=1)
    y = df['STATUS']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Train/Test shapes:", X_train.shape, X_test.shape)

    # 2.7 SMOTE
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print("Balanced classes:", np.bincount(y_train_bal.astype(int)))

    # 2.8 Feature Selection (f_classif)
    selector = SelectKBest(f_classif, k=min(15, X_train_bal.shape[1]))
    X_train_sel = selector.fit_transform(X_train_bal, y_train_bal)
    X_test_sel = selector.transform(X_test)
    selected_features = X.columns[selector.get_support()].tolist()
    print("Selected features:", selected_features)

    # Save
    np.save('scaler.npy', scaler)
    np.save('selector.npy', selector)
    pd.concat([pd.DataFrame(X_train_sel, columns=selected_features), pd.Series(y_train_bal, name='STATUS')], axis=1).to_csv('train_balanced.csv', index=False)
    pd.concat([pd.DataFrame(X_test_sel, columns=selected_features), pd.Series(y_test, name='STATUS')], axis=1).to_csv('test.csv', index=False)
    print("Preprocessing done!")
else:
    print("Warning: Skipping modeling—STATUS invalid.")