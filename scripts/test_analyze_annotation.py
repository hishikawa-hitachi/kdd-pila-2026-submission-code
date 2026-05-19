import logging
import asyncio
from pathlib import Path
from typing import Optional

from llmar.tool.llm.test_analyze_annotation import test_analyze_annotation
from llmar.core.config import LLMARConfig
from llmar.core.run import prepare


async def main(
    recbole_config_dict: Optional[dict] = None,
    recbole_config_file_list: Optional[list[Path]] = None,
    llmar_config: Optional[LLMARConfig] = None,
):
    _, _, _, _, _, _, llmar_config, _, _ = prepare(
        recbole_config_dict,
        recbole_config_file_list,
        llmar_config,
    )

    await test_analyze_annotation(
        llm_task_client=llmar_config.llm_task_client, queries=None, annotation_dict=None
    )


if __name__ == "__main__":
    from llmar.llm.base_impl_bedrock import LLMBedrockClient
    from llmar.core.config import LLMARConfig

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)

    llm_client = LLMBedrockClient()

    llmar_config = LLMARConfig(
        llm_client=llm_client,
        db_path=Path("./vector_db/sample_db"),
    )

    asyncio.run(main(llmar_config=llmar_config))
