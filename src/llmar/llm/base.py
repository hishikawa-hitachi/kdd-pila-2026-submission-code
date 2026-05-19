from typing import Optional, Union, Protocol, runtime_checkable
import numpy.typing as npt


@runtime_checkable
class LLMClient(Protocol):
    async def embed_texts(
        self, texts: list[str], prompt: Optional[str], batch_size: int, **kwargs
    ) -> npt.NDArray: ...
    async def chat_complete(
        self,
        system_prompts: Optional[Union[list[str], str]],
        user_prompts: list[str],
        batch_size: int,
        **kwargs,
    ) -> list[str]: ...
    def get_embedding_dimension(self) -> int: ...
