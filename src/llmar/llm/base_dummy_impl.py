from typing import Optional, Union
import logging

import numpy.typing as npt
import numpy as np


logger = logging.getLogger(__name__)


class LLMDummyClientImpl:
    def __init__(
        self,
    ): ...

    def get_embedding_dimension(self) -> int:
        return 128

    async def embed_texts(
        self,
        texts: list[str],
        prompt: Optional[str],
        batch_size: int,
        **kwargs,
    ) -> npt.NDArray:
        return np.random.rand(len(texts), self.get_embedding_dimension())

    async def chat_complete(
        self,
        system_prompts: Optional[Union[list[str], str]],
        user_prompts: list[str],
        batch_size: int,
        **kwargs,
    ) -> list[str]:
        return [f"This is a dummy response {i}." for i in range(len(user_prompts))]


if __name__ == "__main__":
    # type checking
    from .base import LLMClient

    _: LLMClient = LLMDummyClientImpl()
