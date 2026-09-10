# LLMAR: A Tuning-Free Recommendation Framework for Sparse and Text-Rich Industrial Domains

[![arXiv](https://img.shields.io/badge/arXiv-2604.16379-b31b1b.svg)](https://arxiv.org/abs/2604.16379)
[![PILA '26 @ KDD 2026](https://img.shields.io/badge/PILA%20'26-KDD%202026-1f6feb.svg)](https://pila26-workshop.github.io/)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-3776ab.svg)](https://www.python.org/downloads/release/python-390/)

Official implementation of **LLMAR**, accepted at PILA '26: Workshop on Personal Intelligence in the Agentic AI Era, co-located with ACM SIGKDD KDD 2026, Jeju, Republic of Korea, August 10, 2026.

## Overview

**Paper**: [LLMAR: A Tuning-Free Recommendation Framework for Sparse and Text-Rich Industrial Domains](https://arxiv.org/abs/2604.16379) (arXiv:2604.16379)

**Authors**: Ryogo Hishikawa, Ichiro Kataoka (Hitachi, Ltd. Research and Development Group), Shinya Yuda (Hitachi Power Solutions Co., Ltd.)

This repository provides an implementation of a recommender system that integrates Large Language Models (LLM) and vector database technology.
Additionally, the evaluation settings used in the paper are described in [evaluation_settings](./evaluation_settings/README.md).

The two public datasets used in the paper (MovieLens-1M and Amazon Pantry) can be reproduced with the configuration files in this repository. The industrial dataset referred to as **ISR** in the paper is proprietary in-house data, so neither the data nor its configuration files are released here.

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
* **LLM**: Provides `llmar.llm.base.LLMClient` or `llmar.llm.task_base.LLMTaskClient` interfaces. Implementations using [transformers](https://github.com/huggingface/transformers) and [boto3](https://github.com/boto/boto3) are provided by default.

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

## Citation

If you use this code or refer to our work, please cite the paper:

```bibtex
@misc{hishikawa2026llmar,
  title        = {{LLMAR}: A Tuning-Free Recommendation Framework
                  for Sparse and Text-Rich Industrial Domains},
  author       = {Hishikawa, Ryogo and Kataoka, Ichiro and Yuda, Shinya},
  year         = {2026},
  eprint       = {2604.16379},
  archivePrefix= {arXiv},
  primaryClass = {cs.IR},
  note         = {Presented at the PILA '26 Workshop at ACM SIGKDD KDD 2026},
  url          = {https://arxiv.org/abs/2604.16379}
}
```

## License

The license for this repository is not finalized yet. Until a `LICENSE` file is added, no license is granted, and the code is published for the purpose of documenting the paper's reproducibility. If you would like to use it, please open an issue or contact the authors.
