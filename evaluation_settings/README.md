# Experimental Details and Reproducibility

This directory corresponds to the Experiments section of the paper [LLMAR: A Tuning-Free Recommendation Framework for Sparse and Text-Rich Industrial Domains](https://arxiv.org/abs/2604.16379) (arXiv:2604.16379).

> **Note on the ISR dataset.** The paper also reports results on an industrial dataset referred to as ISR. It is proprietary in-house data, so neither the dataset nor its RecBole configuration files are included here. Settings mentioned below for ISR are documented for reference only.

## RecBole Configuration Files
The training and evaluation configuration files for the following datasets and models have been saved in this directory in RecBole YAML format.

**Datasets**
- MovieLens-1M
- Amazon Pantry

**Models**
- LightGCN
- SASRec
- SASRecF
- LLMAR (Ours)

## Implementation Environment
**Framework and Hardware.** All models were implemented using RecBole, a widely-recognized open-source recommendation framework. The experiments were executed on a Ubuntu 22.04 LTS server, equipped with an NVIDIA GeForce RTX A6000 GPU (48GB VRAM). 

**Optimization.** We utilized the Adam optimizer for all neural parameters. To ensure the reproducibility of our results, the global random seed was fixed to 2020.

## Dataset Preprocessing and Evaluation Protocol
**Data Filtering.** Following the common practice in recommendation literature, we applied a **5-core filtering** strategy, removing users and items with fewer than five interactions. In addition, we retained only interactions with
ratings of 3 or higher.

**Splitting Strategy.** We adopted a **temporal split** (User-wise) to mitigate data leakage and simulate real-world scenarios. For each user, the interaction history was partitioned into training, validation, and test sets with a chronological ratio of 8:1:1. For sequential models (SASRec/SASRecF), the maximum sequence length was capped at 200 (MovieLens), 50 (Amazon Pantry) and 30 (ISR), retaining only the most recent interactions.

**Evaluation Metrics.** We employed the **full-ranking** strategy, where the model ranks all items not interacted with by the user in the training set. Model selection was based on the highest nDCG@10 on the validation set, and we reported the performance of this best-performing checkpoint on the test set.

## Hyperparameter Configuration
For a fair comparison, we tuned the hyperparameters for each model via a grid search on the validation set. We applied an early stopping strategy, terminating training if the validation performance did not improve for 10 (MovieLens-1M) or 20 (Amazon Pantry and ISR) consecutive epochs. The batch size was fixed at 4096 (MovieLens-1M) and 1024 (Amazon Pantry and ISR) for all models.

Following table details the hyperparameter search spaces and the optimal values (highlighted in **bold**) selected for both the Amazon Pantry and MovieLens-1M datasets.

| Model | Hyperparameter | Amazon Pantry | MovieLens-1M |
| :--- | :--- | :--- | :--- |
| **LightGCN** | Embedding Size | 64 | 64 |
| | Layers | 3 | 3 |
| | Loss Type | BPR Loss | BPR Loss |
| | Learning Rate | {1e-2, **1e-3**, 1e-4} | {1e-2, 1e-3, **2e-3**, 1e-4} |
| | Regularization | {1e-2, **1e-3**, 1e-4} | {1e-3, **1e-4**, 1e-5} |
| **SASRec** | Embedding Size | 64 | 64 |
| | Architecture | 2 Layers, 2 Heads, GELU, Dropout 0.5 | 2 Layers, 2 Heads, GELU, Dropout 0.5 |
| | Max Seq. Length | 100 | 100 |
| | Loss Type | Cross Entropy (Full Softmax) | Cross Entropy (Full Softmax) |
| | Learning Rate | {1e-4, **3e-4**, 5e-4} | {1e-4, **5e-4**, 1e-3} |
| **SASRecF** | Embedding Size | 64 | 64 |
| | Architecture | 2 Layers, 2 Heads, GELU, Dropout 0.5 | 2 Layers, 2 Heads, GELU, Dropout 0.5 |
| | Loss Type | Cross Entropy (Full Softmax) | Cross Entropy (Full Softmax) |
| | Learning Rate | {1e-4, **3e-4**, 5e-4} | {1e-4, **1e-3**, 1e-2} |
| | Side Features | [brand, sales type] | [genre] |
| | Pooling Strategy | Sum Pooling | Sum Pooling |
| **LLMAR (Ours)** | Self-Reflect num | 1 | 1 |
| | Annotation Bundle Size | 5 | 5 |
| | Exploit Search Top-k | 5 | 5 |
| | Explore Search (Social) Top-k | 1 | 1 |
| | Explore Search (User) Top-k | 1 | 1 |
| | MMR Diversity (lambda) | 0.5 | 0.5 |
| | Self-Reflect Item Input | 5 | 5 |
| | RRF Constant (k) | 60 | 60 |
| | RRF Candidate Size | Final Top-k × 10 | Final Top-k × 10 |

## Note
To use some evaluation metrics, you need to modify the `get_data_struct` method in RecBole's Collector as follows:

```diff
class Collector(object):
    ...
    def get_data_struct(self):
        """Get all the evaluation resource that been collected.
        And reset some of outdated resource.
        """
        for key in self.data_struct._data_dict:
-            self.data_struct._data_dict[key] = self.data_struct._data_dict[key].cpu()
+            val = self.data_struct._data_dict[key]
+            if hasattr(val, "cpu"):
+                self.data_struct._data_dict[key] = val.cpu()
        returned_struct = copy.deepcopy(self.data_struct)
        for key in ["rec.topk", "rec.meanrank", "rec.score", "rec.items", "data.label"]:
            if key in self.data_struct:
                del self.data_struct[key]
        return returned_struct
```