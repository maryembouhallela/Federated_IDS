import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def create_protocol_encoder() -> OneHotEncoder:
    return OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype="float32",
    )


def fit_protocol_encoder(
    train_features: pd.DataFrame,
) -> tuple[OneHotEncoder, pd.DataFrame]:
    encoder = create_protocol_encoder()
    encoded = encoder.fit_transform(train_features[["Protocol"]])
    names = encoder.get_feature_names_out(["Protocol"])
    encoded_frame = pd.DataFrame(
        encoded,
        columns=names,
        index=train_features.index,
    )
    return encoder, encoded_frame
