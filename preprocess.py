import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def build_preprocessing_pipeline(df, label_col="Label"):
    """
    Builds a safe preprocessing pipeline that:
      - Separates numeric, Yes/No, and categorical columns.
      - Handles missing values safely.
      - Uses median for numeric, most_frequent for Yes/No & categorical.
      - Avoids median errors on non-numeric data.
    """

    # Safe copy of dataframe
    df = df.copy()

    # Columns
    numeric_cols = ['NumImports', 'NumSections', 'SectionEntropy', 'NumDlls', 'NumFunctions']
    yes_no_cols = ['UsesCryptoAPI', 'HasNetworkFunction', 'HasFileIO', 'RansomNote', 'ProcessInjection']
    categorical_cols = [col for col in df.columns if col not in numeric_cols + yes_no_cols + [label_col]]

    # Print for verification
    print("✅ Numeric columns used for median:", numeric_cols)
    print("✅ Yes/No columns used for most_frequent imputer:", yes_no_cols)
    print("✅ Categorical columns used for one-hot:", categorical_cols)

    # Numeric pipeline
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]) if numeric_cols else 'drop'

    # Yes/No pipeline
    yesno_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ]) if yes_no_cols else 'drop'

    # Categorical pipeline
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]) if categorical_cols else 'drop'

    # Combine transformers
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("yesno", yesno_pipeline, yes_no_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    return preprocessor, numeric_cols + yes_no_cols, categorical_cols
