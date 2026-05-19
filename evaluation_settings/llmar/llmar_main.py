from pathlib import Path

from llmar.core.run import run

if __name__ == "__main__":
    from llmar.llm.base_impl_bedrock import LLMBedrockClient
    from llmar.core.config import LLMARConfig

    llm_client = LLMBedrockClient(
        embedding_model="cohere.embed-v4:0",
        chat_model="qwen.qwen3-235b-a22b-2507-v1:0",
        provider="bedrock",
        embedding_dimension=1536,
    )

    llmar_config = LLMARConfig(
        llm_client=llm_client,
        # db_path=Path("./vector_db/amazon-prime-pantry"),
        db_path=Path("./vector_db/ml-1m"),
        self_reflect_num=1,
        interaction_bundle_size=5,
        exploit_annotation_search_top_k=5,
        explore_annotation_search_socially_top_k=1,
        explore_annotation_search_within_user_top_k=1,
        mmr_lambda_for_intra_user_diversity=0.5,
        item_input_num_for_self_reflection=5,
    )

    cur_dir = Path(__file__).parent

    # run(
    #     recbole_config_dict=None,
    #     recbole_config_file_list=[
    #         cur_dir / "common.yaml",
    #         cur_dir / "amazon-prime-pantry.yaml",
    #     ],
    #     llmar_config=llmar_config,
    #     is_item_register_on=True,
    #     is_inter_register_on=True,
    #     is_evaluate_on=True,
    # )

    run(
        recbole_config_dict=None,
        recbole_config_file_list=[cur_dir / "common.yaml", cur_dir / "ml-1m.yaml"],
        llmar_config=llmar_config,
        is_item_register_on=True,
        is_inter_register_on=True,
        is_evaluate_on=True,
    )
