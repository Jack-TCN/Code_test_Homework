"""
M3 Exercise 3 - Titanic classification
Author: Tan Chuno (student version)
Notes:
- This script follows the exercise sheet closely.
- I kept the code a bit more structured so it is easier to explain in class.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_titanic_data() -> pd.DataFrame:
    """
    Try seaborn first because the task specifically asks for it.
    If that fails because of network/cache issues, fall back to the public CSV.
    """
    try:
        df = sns.load_dataset("titanic")
        print("Dataset loaded from seaborn.load_dataset('titanic').")
        return df
    except Exception as exc:
        print(f"Seaborn direct load failed: {exc}")
        print("Trying backup CSV source...")
        backup_url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
        df = pd.read_csv(backup_url)
        print("Dataset loaded from backup CSV.")
        return df


def inspect_dataset(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("FIRST 5 ROWS")
    print(df.head())

    print("\n" + "=" * 70)
    print("SHAPE")
    print(df.shape)

    print("\n" + "=" * 70)
    print("COLUMN NAMES")
    print(df.columns.tolist())

    print("\n" + "=" * 70)
    print("DATA TYPES")
    print(df.dtypes)

    print("\n" + "=" * 70)
    print("MISSING VALUES")
    print(df.isnull().sum().sort_values(ascending=False))


def choose_columns(df: pd.DataFrame) -> pd.DataFrame:
    # I removed columns that are either too sparse or not very useful for this task
    # deck -> too many missing values
    # alive -> same meaning as survived, so it leaks the answer
    # embark_town -> similar info already exists in embarked
    # adult_male -> overlaps with sex + age/who quite a lot
    selected_columns = [
        "pclass", "sex", "age", "sibsp", "parch",
        "fare", "embarked", "class", "who", "alone", "survived"
    ]
    return df[selected_columns].copy()


def build_pipeline(numeric_features, categorical_features) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Logistic Regression is simple, solid, and easy to explain in class
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ]
    )
    return model


def get_top_features(model: Pipeline, top_n: int = 10) -> pd.DataFrame:
    """
    For logistic regression, use absolute coefficient size as a rough importance signal.
    """
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients)
    }).sort_values("abs_coefficient", ascending=False)

    return coef_df.head(top_n)


def main():
    df = load_titanic_data()
    inspect_dataset(df)

    print("\n" + "=" * 70)
    print("SHORT OBSERVATIONS")
    missing_columns = df.columns[df.isnull().sum() > 0].tolist()
    print("Columns with missing values:", missing_columns)

    numeric_features = ["age", "sibsp", "parch", "fare", "pclass"]
    categorical_features = ["sex", "embarked", "class", "who", "alone"]

    print("Numerical features:", numeric_features)
    print("Categorical features:", categorical_features)

    model_df = choose_columns(df)

    X = model_df.drop("survived", axis=1)
    y = model_df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    print("\n" + "=" * 70)
    print("TRAIN / TEST SHAPES")
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)

    model = build_pipeline(numeric_features, categorical_features)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("\n" + "=" * 70)
    print("MODEL EVALUATION")
    print(f"Accuracy: {acc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    print("=" * 70)
    print("TOP FEATURES (by absolute coefficient)")
    top_features = get_top_features(model, top_n=10)
    print(top_features.to_string(index=False))

    print("\n" + "=" * 70)
    print("FINAL NOTES")
    print("- Missing numerical values were filled with median.")
    print("- Missing categorical values were filled with the most frequent value.")
    print("- Categorical variables were encoded with OneHotEncoder.")
    print("- The dataset was split with 80% training and 20% testing.")


if __name__ == "__main__":
    main()
