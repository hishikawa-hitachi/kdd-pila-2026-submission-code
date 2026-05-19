import logging
from pathlib import Path


if __name__ == "__main__":
    ######
    # huggingface impl
    ######
    # from llmar.llm.base_impl import LLMClientImpl

    # huggingface_embed_model_name_or_path = str(
    #     Path(__file__).parents[3] / "hugging_face_models" / "Qwen3-Embedding-0.6B"
    # )
    # huggingface_chat_model_name_or_path = str(
    #     Path(__file__).parents[3] / "hugging_face_models" / "Qwen3-0.6B"
    # )
    # llm_client = LLMClientImpl(
    #     huggingface_embed_model_name_or_path, huggingface_chat_model_name_or_path
    # )

    ######
    # bedrock impl
    ######
    # from llmar.llm.base_impl_bedrock import LLMBedrockClient

    # llm_client = LLMBedrockClient()

    ######
    # dummy
    ######

    from llmar.llm.base_dummy_impl import LLMDummyClientImpl

    llm_client = LLMDummyClientImpl()

    from llmar.core.config import LLMARConfig

    llmar_config = LLMARConfig(
        llm_client=llm_client,
        db_path=Path("./vector_db/sample_db"),
    )

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)

    async def main():
        _embeddings = await llm_client.embed_texts(
            ["This is a test sentence for embedding."], prompt=None, batch_size=1
        )

        _completions = await llm_client.chat_complete(
            system_prompts="You are a helpful assistant.",
            user_prompts=["Hello, how are you?"],
            batch_size=1,
        )

    import asyncio

    asyncio.run(main())
