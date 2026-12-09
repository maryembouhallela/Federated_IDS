import pandas as pd
from sklearn.impute import SimpleImputer


def create_median_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", keep_empty_features=True)


def fit_median_imputer(
    train_features: pd.DataFrame,
    columns: list[str],
) -> tuple[SimpleImputer, pd.DataFrame]:
    imputer = create_median_imputer()
    transformed = imputer.fit_transform(train_features[columns])
    return imputer, pd.DataFrame(transformed, columns=columns, index=train_features.index)
