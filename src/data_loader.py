"""Load and preprocess tabular datasets defined in configs/config.yaml."""
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]


def load_dataset(dataset_config: dict):
    """Load a dataset from UCI URL or local path, return X, y."""
    if dataset_config["name"] == "adult_income":
        df = pd.read_csv(dataset_config["url"], header=None, names=ADULT_COLUMNS, skipinitialspace=True)
    elif dataset_config["source"] == "uci":
        sep = dataset_config.get("separator", ",")
        df = pd.read_csv(dataset_config["url"], sep=sep)
    else:
        df = pd.read_csv(dataset_config["path"])

    df = df.dropna()
    target = dataset_config["target"]

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Check dataset headers.")

    y = df[target]
    X = df.drop(columns=[target])

    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if dataset_config["task"] == "classification":
        # always remap to contiguous 0..n-1 labels -- required by xgboost/lightgbm
        y = LabelEncoder().fit_transform(y.astype(str))

    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
