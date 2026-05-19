from typing import Optional, Union
import os
import logging
import asyncio

import numpy.typing as npt
import numpy as np
import litellm


_PROVIDER = "bedrock"

_EMBEDDING_MODEL = "cohere.embed-v4:0"
_EMBEDDING_DIMENSION = 1536
# _EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"

# _CHAT_MODEL = "jp.anthropic.claude-sonnet-4-5-20250929-v1:0"
# _CHAT_MODEL = "openai.gpt-oss-120b-1:0"
_CHAT_MODEL = "qwen.qwen3-235b-a22b-2507-v1:0"
# _CHAT_MODEL = "jp.amazon.nova-2-lite-v1:0"
# _CHAT_MODEL = "jp.anthropic.claude-haiku-4-5-20251001-v1:0"
# _CHAT_MODEL = "google.gemma-3-12b-it"


logger = logging.getLogger(__name__)


class LLMBedrockClient:
    def __init__(
        self,
        provider: str = _PROVIDER,
        embedding_model: str = _EMBEDDING_MODEL,
        chat_model: str = _CHAT_MODEL,
        embedding_dimension: int = _EMBEDDING_DIMENSION,
    ):
        self.provider = provider
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.embedding_dimension = embedding_dimension
        self.embedding_model_id = self.provider + "/" + self.embedding_model
        self.chat_model_id = self.provider + "/" + self.chat_model

    async def embed_texts(
        self,
        texts: list[str],
        prompt: Optional[str],
        batch_size: int,
        **kwargs,
    ) -> npt.NDArray:
        if prompt is None:
            input_type = "search_document"
        else:
            input_type = "search_query"

        logger.debug(f"Embedding {len(texts)} texts")

        embeddings = []
        for i in range(0, len(texts), batch_size):
            logger.debug(f"Embedding texts batch from {i} to {i + batch_size}")
            batch_texts = texts[i : i + batch_size]
            batch_embeddings = await litellm.aembedding(
                self.embedding_model_id,
                input=batch_texts,
                region_name=os.environ.get("AWS_REGION_NAME"),
                aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
                input_type=input_type,
                **kwargs,
            )
            for data in batch_embeddings.data:
                embeddings.append(data["embedding"])

            usage = batch_embeddings.usage
            if usage is not None:
                logger.debug(f"Embedding usage info: {usage.model_dump_json(indent=2)}")

        ret = np.array(embeddings)
        logger.debug(f"Generated embeddings shape: {ret.shape}")
        return ret

    async def chat_complete(
        self,
        system_prompts: Optional[Union[list[str], str]],
        user_prompts: list[str],
        batch_size: int,
        **kwargs,
    ) -> list[str]:
        if system_prompts is None:
            messages_list = [
                [{"content": prompt, "role": "user"}] for prompt in user_prompts
            ]
        elif isinstance(system_prompts, str):
            messages_list = [
                [
                    {"content": system_prompts, "role": "system"},
                    {"content": prompt, "role": "user"},
                ]
                for prompt in user_prompts
            ]
        elif isinstance(system_prompts, list):
            messages_list = [
                [
                    {"content": system_prompt, "role": "system"},
                    {"content": prompt, "role": "user"},
                ]
                for system_prompt, prompt in zip(system_prompts, user_prompts)
            ]
        else:
            raise ValueError("system_prompts must be None, str, or list[str]")

        logger.debug(f"Chat completing {len(messages_list)} prompts")
        completions = list[str]()
        for i in range(0, len(messages_list), batch_size):
            logger.debug(f"Chat completing messages batch from {i} to {i + batch_size}")
            batch_messages = messages_list[i : i + batch_size]
            tasks = [
                litellm.acompletion(
                    self.chat_model_id,
                    messages=messages,
                    region_name=os.environ.get("AWS_REGION_NAME"),
                    aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
                    aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
                    **kwargs,
                )
                for messages in batch_messages
            ]
            batch_completions = await asyncio.gather(*tasks)
            for batch_completion in batch_completions:
                from litellm import ModelResponse, Choices

                assert isinstance(batch_completion, ModelResponse)

                # Check usage
                if hasattr(batch_completion, "usage"):
                    usage = batch_completion.usage  # pyright: ignore[reportAttributeAccessIssue]
                    try:
                        usage_json = usage.model_dump_json(indent=2)
                    except Exception:
                        ...
                    else:
                        logger.debug(f"Chat completion usage info: {usage_json}")

                choices = batch_completion.choices
                assert isinstance(choices, list) and choices, (
                    "No choices returned in completion response"
                )
                choice = choices[0]
                assert isinstance(choice, Choices)
                content = choice.message.content
                assert content is not None, "No content in choice message"
                completions.append(content)

        for i, (message, completion) in enumerate(zip(messages_list, completions)):
            logger.debug(f"Message {i}:")
            for prompt in message:
                for key, value in prompt.items():
                    logger.debug(f"{key}: {value}")
            logger.debug(f"Completion {i}: \n{completion}")

        return completions

    def get_embedding_dimension(self) -> int:
        return self.embedding_dimension
