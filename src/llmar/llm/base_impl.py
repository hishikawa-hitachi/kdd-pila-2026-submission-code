from typing import Optional, Union
import logging

from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
import numpy.typing as npt


logger = logging.getLogger(__name__)

DEFAULT_HUGGINGFACE_EMBED_MODEL_NAME_OR_PATH: str = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_HUGGINGFACE_CHAT_MODEL_NAME_OR_PATH: str = "Qwen/Qwen3-0.6B"


class LLMClientImpl:
    def __init__(
        self,
        huggingface_embed_model_name_or_path: str = DEFAULT_HUGGINGFACE_EMBED_MODEL_NAME_OR_PATH,
        huggingface_chat_model_name_or_path: str = DEFAULT_HUGGINGFACE_CHAT_MODEL_NAME_OR_PATH,
    ):
        self.huggingface_embed_model_name_or_path = huggingface_embed_model_name_or_path
        self.huggingface_chat_model_name_or_path = huggingface_chat_model_name_or_path

        self.chat_model = AutoModelForCausalLM.from_pretrained(
            self.huggingface_chat_model_name_or_path, dtype="auto", device_map="auto"
        )
        self.chat_tokenizer = AutoTokenizer.from_pretrained(
            self.huggingface_chat_model_name_or_path
        )
        self.embed_model = SentenceTransformer(
            self.huggingface_embed_model_name_or_path
        )
        self.embed_tokenizer = None

        self.think_end_id = None
        self.think_start_id = None
        if "Qwen3" in huggingface_chat_model_name_or_path:
            self.think_end_id = self.chat_tokenizer.encode(
                "</think>", add_special_tokens=False
            )[0]
            self.think_start_id = self.chat_tokenizer.encode(
                "<think>", add_special_tokens=False
            )[0]

    def get_embedding_dimension(self) -> int:
        dimension = self.embed_model.get_sentence_embedding_dimension()
        if dimension is None:
            raise ValueError("Embedding dimension could not be determined.")
        return dimension

    async def embed_texts(
        self,
        texts: list[str],
        prompt: Optional[str],
        batch_size: int,
        **kwargs,
    ) -> npt.NDArray:
        # Load the model
        logger.info(f"Model prompts: {self.embed_model.prompts}")

        if prompt is None:
            embeddings = self.embed_model.encode(
                texts, prompt_name=None, batch_size=batch_size, **kwargs
            )
        else:
            self.embed_model.prompts["custom_embedding_prompt"] = prompt
            embeddings = self.embed_model.encode(
                texts,
                prompt_name="custom_embedding_prompt",
                batch_size=batch_size,
                **kwargs,
            )
            self.embed_model.prompts.pop("custom_embedding_prompt")

        logger.info(f"Generated embeddings with shape: {embeddings.shape}")
        return embeddings

    @staticmethod
    def _separate_think_and_final_tokens(
        generated_ids_sequence,
        think_start_id: int,
        think_end_id: int,
    ) -> tuple[list[int], list[int]]:
        """
        Separate a single sequence of token IDs into think tokens and final tokens.

        Args:
            generated_ids_sequence: List or tensor of token IDs for one generated sequence
            think_start_id: Token ID for <think>
            think_end_id: Token ID for </think>

        Returns:
            (think_tokens, final_tokens): Tuple of two lists of token IDs
            - If no tags found: ([], all_tokens)
            - If only start tag or mismatched tags: ([], all_tokens)
            - If valid tags: (tokens_between_tags, tokens_after_end_tag)
        """
        # Convert to list if tensor
        if hasattr(generated_ids_sequence, "tolist"):
            seq = generated_ids_sequence.tolist()
        else:
            seq = list(generated_ids_sequence)

        # Find first occurrence of think_start_id
        try:
            start_idx = seq.index(think_start_id)
        except ValueError:
            # No think start tag found - all content goes to final
            return [], seq

        # Find first occurrence of think_end_id after start_idx
        try:
            end_idx = seq[start_idx + 1 :].index(think_end_id) + start_idx + 1
        except ValueError:
            # No think end tag found - treat as if no tags exist
            return [], seq

        # Extract tokens
        # Tokens from start_idx+1 to end_idx (exclusive) are think tokens
        # We exclude the <think> and </think> tokens themselves
        think_tokens = seq[start_idx + 1 : end_idx]

        # Tokens after end_idx+1 are final tokens
        final_tokens = seq[end_idx + 1 :]

        return think_tokens, final_tokens

    async def chat_complete(
        self,
        system_prompts: Optional[Union[list[str], str]],
        user_prompts: list[str],
        batch_size: int,
        **kwargs,
    ) -> list[str]:
        if (
            "Qwen3" in self.huggingface_chat_model_name_or_path
            and "max_new_tokens" not in kwargs
        ):
            kwargs["max_new_tokens"] = 4096

        # 1. Prepare multiple prompts
        if system_prompts is None:
            messages = [
                [{"role": "user", "content": user_prompt}]
                for user_prompt in user_prompts
            ]
        elif isinstance(system_prompts, str):
            messages = [
                [
                    {"role": "system", "content": system_prompts},
                    {"role": "user", "content": user_prompt},
                ]
                for user_prompt in user_prompts
            ]
        else:
            if len(system_prompts) > len(user_prompts):
                logger.warning(
                    "The length of system_prompts does not match the length of user_prompts. Truncating system_prompts."
                )
            elif len(system_prompts) < len(user_prompts):
                logger.warning(
                    "The length of system_prompts does not match the length of user_prompts. Truncating user_prompts."
                )
            messages = [
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                for system_prompt, user_prompt in zip(system_prompts, user_prompts)
            ]

        self.chat_tokenizer.padding_side = "left"

        # batch process
        _return_think_texts: list[str] = []
        return_final_texts: list[str] = []
        for i in range(0, len(messages), batch_size):
            batched_messages = messages[i : i + batch_size]
            logger.info(f"Message {i}-{i + batch_size}")

            # 2. Apply chat template to each
            texts = [
                self.chat_tokenizer.apply_chat_template(
                    message, tokenize=False, add_generation_prompt=True
                )
                for message in batched_messages
            ]

            # 3. Tokenize in batch (with padding=True)
            model_inputs = self.chat_tokenizer(
                texts, return_tensors="pt", padding=True
            ).to(self.chat_model.device)

            logger.debug("Model inputs:")
            logger.debug(model_inputs)

            # 4. Execute generation

            logger.debug(f"Think end ID: {self.think_end_id}")
            logger.debug(f"Think start ID: {self.think_start_id}")

            generated_ids = self.chat_model.generate(**model_inputs, **kwargs)
            logger.debug("Generated IDs:")
            logger.debug(generated_ids)

            # 5. Decode and display results
            # Get the input token length (maximum length within the batch)
            input_len = model_inputs.input_ids.shape[1]

            # Exclude the input portion
            generated_ids_trimmed = generated_ids[:, input_len:]

            # Process each sequence in the batch separately
            _batch_think_texts = []
            batch_final_texts = []

            for sequence_idx in range(generated_ids_trimmed.shape[0]):
                sequence = generated_ids_trimmed[sequence_idx]

                if self.think_start_id is None or self.think_end_id is None:
                    # If think tags are not defined, decode entire sequence as final text
                    final_text = self.chat_tokenizer.decode(
                        sequence, skip_special_tokens=True
                    )
                    _batch_think_texts.append("")
                    batch_final_texts.append(final_text.strip())
                    think_tokens = []
                else:
                    # Separate think and final tokens at token ID level
                    think_tokens, final_tokens = (
                        LLMClientImpl._separate_think_and_final_tokens(
                            sequence,
                            self.think_start_id,
                            self.think_end_id,
                        )
                    )

                # Decode separately
                # For think tokens: decode without special tokens
                if len(think_tokens) > 0:
                    think_text = self.chat_tokenizer.decode(
                        think_tokens, skip_special_tokens=True
                    )
                else:
                    think_text = ""

                # For final tokens: decode without special tokens
                if len(final_tokens) > 0:
                    final_text = self.chat_tokenizer.decode(
                        final_tokens, skip_special_tokens=True
                    )
                else:
                    final_text = ""

                _batch_think_texts.append(think_text.strip())
                batch_final_texts.append(final_text.strip())

            logger.debug("Think texts:")
            logger.debug(_batch_think_texts)
            logger.debug("Final texts:")
            logger.debug(batch_final_texts)

            _return_think_texts.extend(_batch_think_texts)
            return_final_texts.extend(batch_final_texts)

        return return_final_texts


if __name__ == "__main__":
    # type checking
    from .base import LLMClient

    _: LLMClient = LLMClientImpl()
