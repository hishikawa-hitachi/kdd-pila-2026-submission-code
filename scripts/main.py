from pathlib import Path

from llmar.core.run import run

if __name__ == "__main__":
    from llmar.llm.base_impl_bedrock import LLMBedrockClient
    from llmar.core.config import LLMARConfig
    from llmar.recbole.default_settings import DEFAULT_RECBOLE_CONFIG_DICT

    # Use the AWS Bedrock sample as the LLMClient implementation
    # The model can be switched by specifying the model name in arguments
    # * Requires prior AWS credential configuration
    llm_client = LLMBedrockClient()

    # Inject DBClient implementation (default local LanceDB implementation is used since unspecified here)
    # If scaling is required, a separate DBClient implementation can be created and injected
    
    # Inject other hyperparameters via the Config object
    llmar_config = LLMARConfig(
        llm_client=llm_client,
        db_path=Path("./vector_db/sample"),
    )

    # Execute from dataset preprocessing to evaluation based on RecBole settings
    # Note: All progress of item and interaction registration is saved to the DB.
    # This allows resuming from the middle even if interrupted by API errors,
    # reducing the risk of data loss.
    run(
        recbole_config_dict=DEFAULT_RECBOLE_CONFIG_DICT,
        recbole_config_file_list=None,
        llmar_config=llmar_config,
        is_item_register_on=True,
        is_inter_register_on=True,
        is_evaluate_on=True,
    )