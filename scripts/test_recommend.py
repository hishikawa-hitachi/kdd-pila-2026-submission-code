import logging
import asyncio
from pathlib import Path

from llmar.core.run import test_recommend_item_to_user

if __name__ == "__main__":
    from llmar.llm.base_impl_bedrock import LLMBedrockClient

    llm_client = LLMBedrockClient()

    from llmar.core.config import LLMARConfig

    llmar_config = LLMARConfig(
        llm_client=llm_client,
        self_reflect_num=0,
        db_path=Path("./vector_db/ml-1m-to-keep100users-cohere-qwen3"),
    )

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)

    async def main():
        await test_recommend_item_to_user(
            llmar_config,
            user_id=65,
            queries=None,
            # queries=["I want a sci-fi movie"],
            top_k=5,
        )

    import time

    start = time.time()
    asyncio.run(main())
    end = time.time()
    print(f"Total time: {end - start} seconds")
