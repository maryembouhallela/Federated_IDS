import pandas as pd
from sklearn.preprocessing import StandardScaler


def create_standard_scaler() -> StandardScaler:
    return StandardScaler()


def fit_standard_scaler(
    train_features: pd.DataFrame,
    columns: list[str],
) -> tuple[StandardScaler, pd.DataFrame]:
    scaler = create_standard_scaler()
    transformed = scaler.fit_transform(train_features[columns])
    return scaler, pd.DataFrame(transformed, columns=columns, index=train_features.index)
