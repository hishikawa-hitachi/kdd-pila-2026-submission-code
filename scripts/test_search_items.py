import asyncio
import logging
from pathlib import Path


logger = logging.getLogger(__name__)

if __name__ == "__main__":
    from llmar.llm.base_impl_bedrock import LLMBedrockClient
    from llmar.core.config import LLMARConfig

    llm_client = LLMBedrockClient()

    llmar_config = LLMARConfig(
        llm_client=llm_client,
        db_path=Path("./vector_db/sample_db"),
    )

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)

    async def main():
        queries = ["I want a sci-fi movie"]

        embeddings = await llm_client.embed_texts(
            queries, prompt="search_query", batch_size=16
        )
        searched_items = await llmar_config.db_client.search_items(embeddings, top_k=10)

        for i, query in enumerate(queries):
            logger.debug(f"Query {i}: {query}")
        logger.debug("Search Results:")
        for item in searched_items:
            logger.debug(f"item_id: {item.item_id}")
            logger.debug(f"description: {item.description}")
            logger.debug("\n---\n")

    asyncio.run(main())
