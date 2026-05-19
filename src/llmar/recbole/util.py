from __future__ import annotations
from typing import TYPE_CHECKING, Generator
from enum import Enum
import logging

import numpy as np
from recbole.data.interaction import Interaction

if TYPE_CHECKING:
    from recbole.data.dataset import Dataset

logger = logging.getLogger(__name__)


class FeatureType(Enum):
    USER = "user"
    ITEM = "item"
    INTERACTION = "interaction"


def get_feature_columnar_data_of_dataset(
    dataset: Dataset, feature_type: FeatureType
) -> Interaction:
    """Extract feature data directly from the dataset"""
    if feature_type == FeatureType.USER:
        logger.debug("Getting user feature columnar data")
        feat_columnar_data = dataset.user_feat
    elif feature_type == FeatureType.ITEM:
        logger.debug("Getting item feature columnar data")
        feat_columnar_data = dataset.item_feat
    elif feature_type == FeatureType.INTERACTION:
        logger.debug("Getting interaction feature columnar data")
        feat_columnar_data = dataset.inter_feat
    else:
        raise ValueError(f"Unknown element type: {feature_type}")

    if feat_columnar_data is None:
        raise ValueError(f"{feature_type.value.capitalize()} feature is None.")

    if not isinstance(feat_columnar_data, Interaction):
        raise ValueError(
            f"{feature_type.value.capitalize()} feature is not Interaction type."
        )

    return feat_columnar_data


def get_feature_field_names(dataset: Dataset, feature_type: FeatureType) -> list[str]:
    """Extract feature field names directly from the dataset"""
    feat_columnar_data = get_feature_columnar_data_of_dataset(dataset, feature_type)
    return list(feat_columnar_data.columns)


def get_feature_len(dataset: Dataset, feature_type: FeatureType) -> int:
    """Extract the number of features directly from the dataset"""
    if feature_type == FeatureType.USER:
        return dataset.user_num
    elif feature_type == FeatureType.ITEM:
        return dataset.item_num
    elif feature_type == FeatureType.INTERACTION:
        return dataset.inter_num
    else:
        raise ValueError(f"Unknown element type: {feature_type}")


def get_specific_row_dict_of_columnar_data(
    dataset: Dataset, columnar_data: Interaction, index: int
) -> dict:
    """Extract a specific row from feature data in dictionary format. Dataset is also needed for data conversion."""
    negative_sampling_prefix = dataset.config["NEG_PREFIX"]
    field_names = columnar_data.columns

    feature_dict = dict()
    for field_name in field_names:
        field_internal_value = columnar_data[field_name][index].numpy()

        # For negatively sampled fields, remove the prefix for subsequent ID conversion
        if isinstance(field_name, str) and field_name.startswith(
            negative_sampling_prefix
        ):
            field_name_tmp = field_name.removeprefix(negative_sampling_prefix)
        else:
            field_name_tmp = field_name

        # If the field is a token attribute, RecBole has converted it to an internal ID, so it needs to be converted back
        if field_name_tmp in dataset.field2id_token:
            field_public_value = dataset.id2token(field_name_tmp, field_internal_value)
        else:
            field_public_value = field_internal_value

        # 1. For NumPy arrays (ndarray) -> convert to list
        if isinstance(field_public_value, np.ndarray):
            field_public_value = field_public_value.tolist()

        # 2. For NumPy scalar values (int64, float32, str_, etc.) -> convert to standard type
        # np.generic is the parent class of all NumPy scalar types
        elif isinstance(field_public_value, np.generic):
            field_public_value = field_public_value.item()

        if isinstance(field_public_value, list):
            field_public_value = [v for v in field_public_value if v != "[PAD]"]

        feature_dict[field_name] = field_public_value
    return feature_dict


def get_specific_row_dict_of_dataset(
    dataset: Dataset, feature_type: FeatureType, index: int
) -> dict:
    """Extract a specific row directly from the dataset in dictionary format."""
    feat_columnar_data = get_feature_columnar_data_of_dataset(dataset, feature_type)
    return get_specific_row_dict_of_columnar_data(dataset, feat_columnar_data, index)


def data_dict_generator(
    dataset: Dataset, columnar_data: Interaction
) -> Generator[dict, None, None]:
    """Generator that yields dictionary-formatted data row by row from feature data. Dataset is also needed for data conversion."""
    field_names = list(columnar_data.columns)
    logger.debug(f"Field names: {field_names}")

    feature_len = len(columnar_data)
    logger.debug(f"Feature length: {feature_len}")

    for i in range(feature_len):
        yield get_specific_row_dict_of_columnar_data(dataset, columnar_data, i)


def feature_dict_generator(
    dataset: Dataset, feature_type: FeatureType
) -> Generator[dict, None, None]:
    """Generator that yields dictionary-formatted data row by row directly from the dataset."""
    feat_columnar_data = get_feature_columnar_data_of_dataset(dataset, feature_type)
    yield from data_dict_generator(dataset, feat_columnar_data)


def separate_negative_sampling_dict(
    dataset: Dataset, data_dict: dict
) -> tuple[dict, dict]:
    """Separate negatively sampled fields from the original fields."""
    negative_sampling_prefix = dataset.config["NEG_PREFIX"]
    positive_dict = dict()
    negative_sampling_dict = dict()
    for k, v in data_dict.items():
        if isinstance(k, str) and k.startswith(negative_sampling_prefix):
            original_key = k.removeprefix(negative_sampling_prefix)
            negative_sampling_dict[original_key] = v
        else:
            positive_dict[k] = v
    return positive_dict, negative_sampling_dict


def separate_feature_dict(dataset: Dataset, data_dict: dict) -> dict[FeatureType, dict]:
    """Separate fields of the specified feature type from other fields."""
    user_feature_names = get_feature_field_names(dataset, FeatureType.USER)
    item_feature_names = get_feature_field_names(dataset, FeatureType.ITEM)
    interaction_feature_names = get_feature_field_names(
        dataset, FeatureType.INTERACTION
    )
    user_dict = {k: v for k, v in data_dict.items() if k in user_feature_names}
    item_dict = {k: v for k, v in data_dict.items() if k in item_feature_names}
    interaction_dict = {
        k: v for k, v in data_dict.items() if k in interaction_feature_names
    }
    return {
        FeatureType.USER: user_dict,
        FeatureType.ITEM: item_dict,
        FeatureType.INTERACTION: interaction_dict,
    }
