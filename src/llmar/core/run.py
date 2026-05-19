import logging
import sys
from logging import getLogger
from pathlib import Path
from typing import Optional, Any
import asyncio

import torch.distributed as dist
from recbole.config import Config
from recbole.data import (
    create_dataset,
    data_preparation,
)
from recbole.utils import (
    init_logger,
    init_seed,
    set_color,
    get_environment,
)
from recbole.data.dataset import Dataset

from llmar.recbole.model import LLMAR
from llmar.recbole.trainer import LLMARTrainer
from llmar.recbole.default_settings import DEFAULT_RECBOLE_CONFIG_DICT
from llmar.core.item import register_items_in_db
from llmar.core.inter import annotate_user_interactions, register_interactions
from llmar.core.config import LLMARConfig
from recbole.data.dataloader.general_dataloader import TrainDataLoader
from recbole.trainer import Trainer
from recbole.data.dataloader import FullSortEvalDataLoader


def run(
    recbole_config_dict: Optional[dict] = None,
    recbole_config_file_list: Optional[list[Path]] = None,
    llmar_config: Optional[LLMARConfig] = None,
    is_item_register_on: bool = True,
    is_inter_register_on: bool = True,
    is_evaluate_on: bool = True,
):
    (
        config,
        logger,
        dataset,
        train_data,
        valid_data,
        test_data,
        llmar_config,
        model,
        trainer,
    ) = prepare(
        recbole_config_dict,
        recbole_config_file_list,
        llmar_config,
    )

    # model training
    logger.info("training...")
    if isinstance(train_data, TrainDataLoader):
        asyncio.run(
            train(
                dataset,
                train_data,
                llmar_config,
                is_item_register_on=is_item_register_on,
                is_inter_register_on=is_inter_register_on,
            )
        )
    else:
        raise ValueError("train_data is not TrainDataLoader")

    # model evaluation
    if is_evaluate_on:
        logger.info("evaluating...")
        if isinstance(test_data, FullSortEvalDataLoader):
            test_result = evaluate(trainer, test_data)
        else:
            raise ValueError("test_data is not FullSortEvalDataLoader")
        logger.info(set_color("test result", "yellow") + f": {test_result}")

    logger.info("finalizing...")
    environment_tb = get_environment(config)
    logger.info(
        "The running environment of this training is as follows:\n"
        + environment_tb.draw()  # pyright: ignore[reportOperatorIssue]
    )

    if not config["single_spec"]:
        dist.destroy_process_group()


def prepare(
    recbole_config_dict: Optional[dict] = None,
    recbole_config_file_list: Optional[list[Path]] = None,
    llmar_config: Optional[LLMARConfig] = None,
) -> tuple[
    Config, logging.Logger, Dataset, Any, Any, Any, LLMARConfig, LLMAR, LLMARTrainer
]:
    if recbole_config_file_list is None and recbole_config_dict is None:
        recbole_config_dict = DEFAULT_RECBOLE_CONFIG_DICT

    # configurations initialization
    config = Config(
        config_dict=recbole_config_dict,
        config_file_list=recbole_config_file_list,
        model="BPR",
    )
    # Force CPU usage, otherwise GPU will be used automatically
    config["device"] = "cpu"
    init_seed(config["seed"], config["reproducibility"])

    # logger initialization
    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)

    # test configuration initialization
    if llmar_config is None:
        llmar_config = LLMARConfig()

    # dataset filtering
    logger.info("loading dataset...")
    dataset: Dataset = create_dataset(config)
    logger.info(dataset)

    # dataset splitting
    logger.info("setting dataloader and splitting dataset...")
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # dependency injection setup
    logger.info("setting up dependencies...")

    # model loading and initialization
    logger.info("loading model...")
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])  # pyright: ignore[reportOptionalOperand]
    model = LLMAR(config, dataset, llmar_config)
    logger.info(model)

    # trainer loading and initialization
    logger.info("setting trainer...")
    trainer = LLMARTrainer(config, model, llmar_config)

    return (
        config,
        logger,
        dataset,
        train_data,
        valid_data,
        test_data,
        llmar_config,
        model,
        trainer,
    )


async def train(
    dataset: Dataset,
    train_data: TrainDataLoader,
    llmar_config: LLMARConfig,
    is_item_register_on: bool,
    is_inter_register_on: bool,
):
    if is_item_register_on:
        await register_items_in_db(
            dataset,
            llmar_config.llm_task_client,
            llmar_config.db_client,
            embedding_batch_size=llmar_config.embedding_batch_size,
            chat_completion_batch_size=llmar_config.chat_completion_batch_size,
        )

    if is_inter_register_on:
        await register_interactions(
            dataset=dataset,
            train_data=train_data,
            db_client=llmar_config.db_client,
        )

        await annotate_user_interactions(
            dataset=dataset,
            db_client=llmar_config.db_client,
            llm_task_client=llmar_config.llm_task_client,
            interaction_bundle_size=llmar_config.interaction_bundle_size,
            embedding_batch_size=llmar_config.embedding_batch_size,
            chat_completion_batch_size=llmar_config.chat_completion_batch_size,
        )


def evaluate(trainer: Trainer, test_data: FullSortEvalDataLoader):
    test_result = trainer.evaluate(
        test_data,
        load_best_model=False,
        show_progress=True,
    )
    return test_result


async def test_recommend_item_to_user(
    llmar_config: LLMARConfig, user_id: int, queries: Optional[list[str]], top_k: int
):
    await LLMAR.recommend_item_to_user(llmar_config, user_id, queries, top_k)
