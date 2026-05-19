# KDD PILA 2026 Submission code

## Overview

This repository provides an implementation of a recommender system that integrates Large Language Models (LLM) and vector database technology.
Additionally, the evaluation settings used in the paper are described in [evaluation_settings](./evaluation_settings/README.md).

## Key Features

### LLM Integration

The reasoning capabilities of LLMs are incorporated into the core of the recommendation process.

* **Inference-Driven Annotation**:
Infers and annotates potential motivations and intentions behind the user's interaction history.
* **Dual-Retrieval Strategy**:
Utilizes approaches for both known interests (Exploitation) and the exploration of the unknown (Exploration) to perform retrieval based on motivations extracted by the LLM.
* **Iterative Search & Verification**:
Generates motivation-based item search queries and has the LLM self-evaluate (Reflect) the search results to resolve discrepancies between user intent and results.

### Integration with Libraries

Integrates with existing powerful libraries to ensure practicality and performance.

* **[RecBole](https://github.com/RUCAIBox/RecBole)**: Enhances dataset reusability and facilitates standard performance evaluation.
* **[LanceDB](https://github.com/lancedb/lancedb)**: Enables high-speed vector search in local environments.

### Flexible Architecture

* **Adoption of Dependency Injection (DI) Pattern**:
Major components are defined as interfaces and can be swapped with arbitrary implementations.
* **Vector DB**: Provides the `llmar.db.base.DBClient` interface. A [LanceDB](https://github.com/lancedb/lancedb) implementation is provided by default.
* **LLM**: Provides `llmar.llm.base.LLMClient` or `llmar.llm.task_base.LLMTaskClient` interfaces. Implementations using [transformers](https://www.google.com/search?q=https://github.com/huggingface/transformers) and [boto3](https://www.google.com/search?q=https://github.com/boto/boto3) are provided by default.

* **High Throughput via Asynchronous Processing**:
All processes, such as retrieval, text generation, and embedding, assume asynchronous execution using `asyncio`. This minimizes I/O latency when using LLM APIs and maximizes throughput.

## Quick Start

### 1. Environment Setup

```bash
git clone this_repository
pip install -r requirements.txt # or `pip install .`

# If using AWS Bedrock, please configure AWS credentials
# Place appropriate access keys in ~/.aws/credentials

```

### 2. Dataset Preparation

This system supports RecBole's atomic file format.

Please refer to [RecBole Dataset](https://github.com/RUCAIBox/RecSysDatasets) for details and data acquisition methods.

**Requirements:**

* Both `*.item` and `*.inter` files are required.
* **`*.item`**: Must contain rich metadata like MovieLens or AmazonPrimePantry for item description generation and vector search.
* **`*.inter`**: Timestamp information is mandatory for handling time-series data.

### 3. Execution

Run the main recommendation pipeline with the following command:

```bash
python scripts/main.py

```

The execution flow is as follows:

1. Dataset loading and preprocessing (RecBole format)
2. Item Description generation using LLM
3. Creation of Annotations for user interactions
4. Recommendation model training
5. Evaluation using standard metrics (Recall, NDCG, MRR, etc.) on test data

## Advanced Usage

### Customization and Configuration

As shown in the `main.py` example, components can be customized using Dependency Injection. Hyperparameters can also be flexibly adjusted.

```python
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

```

### Utilities

#### LanceDB Viewer

To visually verify generated Annotations and Item Descriptions, you can launch a web viewer using [lance-data-viewer](https://github.com/lance-format/lance-data-viewer).

```bash
./scripts/up_lancedb_viewer.sh your_db_path

```

#### Testing and Debugging

* **Log Check**: Run various Python scripts in the `scripts` directory to check detailed logs of the recommendation process.
* **Dataset Reduction**: Use the `drop_user.py` script to reduce the RecBole dataset on a user basis. This enables rapid testing using small-scale datasets.
