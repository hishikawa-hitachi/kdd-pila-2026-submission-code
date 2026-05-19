import logging
import asyncio
from pathlib import Path
from typing import Optional

from llmar.tool.llm.test_annotate_interactions import annotate_user_interactions
from llmar.core.config import LLMARConfig
from llmar.core.run import prepare


async def main(
    recbole_config_dict: Optional[dict] = None,
    recbole_config_file_list: Optional[list[Path]] = None,
    llmar_config: Optional[LLMARConfig] = None,
):
    _, _, dataset, _, _, _, llmar_config, _, _ = prepare(
        recbole_config_dict,
        recbole_config_file_list,
        llmar_config,
    )

    await annotate_user_interactions(
        dataset=dataset,
        db_client=llmar_config.db_client,
        llm_task_client=llmar_config.llm_task_client,
        interaction_bundle_size=5,
        start_ind=0,
        end_ind=5,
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
