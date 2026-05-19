from pathlib import Path
from typing import Optional


from llmar.recbole.default_settings import DEFAULT_RECBOLE_CONFIG_DICT
from llmar.core.config import LLMARConfig
from llmar.core.run import prepare


def main(
    recbole_config_dict: Optional[dict] = None,
    recbole_config_file_list: Optional[list[Path]] = None,
    llmar_config: Optional[LLMARConfig] = None,
):
    _, _, dataset, _, _, _, llmar_config, _, _ = prepare(
        recbole_config_dict,
        recbole_config_file_list,
        llmar_config,
    )

    print(f"{dataset.item_num=}")
    print(f"{dataset.user_num=}")
    print(f"{dataset.inter_num=}")


if __name__ == "__main__":
    from llmar.llm.base_impl_bedrock import LLMBedrockClient

    llm_client = LLMBedrockClient()

    DEFAULT_RECBOLE_CONFIG_DICT["datapath"] = "./dataset/"
    DEFAULT_RECBOLE_CONFIG_DICT["dataset"] = "ml-1m"

    llmar_config = LLMARConfig(
        llm_client=llm_client,
        db_path=Path("./vector_db/sample_db"),
    )

    main(llmar_config=llmar_config)
