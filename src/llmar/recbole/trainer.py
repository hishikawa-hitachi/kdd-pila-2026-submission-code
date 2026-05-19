import logging

from recbole.trainer import Trainer

from recbole.config.configurator import Config
from recbole.model.abstract_recommender import AbstractRecommender
import numpy.typing as npt

# from .db import DBClientABC
# from .llm import LLMClientABC
from llmar.db.base import AnnotationSchema
from llmar.core.config import LLMARConfig

logger = logging.getLogger(__name__)


def from_train_data_to_annotations(train_data, embeddings): ...


def create_annotations(
    description: str, embedding: npt.NDArray, interaction
) -> list[AnnotationSchema]: ...


class LLMARTrainer(Trainer):
    def __init__(
        self,
        config: Config,
        model: AbstractRecommender,
        llmar_config: LLMARConfig,
    ):
        super(LLMARTrainer, self).__init__(config, model)
        self.llmar_config = llmar_config

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        raise NotImplementedError
