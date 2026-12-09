## SentiLLM

> **The Official Implementation of "SentiLLM: A Multimodal Sentiment Analysis Framework via Semantic-Aligned Structured Abstraction." SentiLLM is accepted by ACM MM 2026!**


## 📖 Overview

**SentiLLM** is a novel Multimodal Sentiment Analysis (MSA) framework designed to bridge the gap between raw multimodal data and Large Language Models. By leveraging **Semantic-Aligned Structured Abstraction**, SentiLLM effectively captures nuanced sentiment cues across text, audio, and visual modalities.

![Model Architecture](./model.png)

---

## 🛠️ Preparation

### 1. Datasets

Please download the datasets (MOSI, MOSEI, CH-SIMS, CH-SIMS v2) and place them in the `playground/data` directory.

| Dataset Collection | Source |
| --- | --- |
| **Multimodal Datasets** | [📂 Google Drive](https://drive.google.com/drive/folders/1A2S4pqCHryGmiqnNSPLv7rEg63WvjCSk) |

### 2. Model Checkpoints

Download the LLM backbones and save them to `playground/checkpoints`.

| Model | Hugging Face | ModelScope |
| --- | --- | --- |
| **Qwen2.5-1.5B** | [Download](https://huggingface.co/Qwen/Qwen2.5-1.5B) | [Download](https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B/) |
| **Gemma-2-2B-it** | [Download](https://huggingface.co/google/gemma-2-2b-it) | [Download](https://www.modelscope.cn/models/LLM-Research/gemma-2-2b-it) |
| **Llama-3.2-1B** | [Download](https://huggingface.co/meta-llama/Llama-3.2-1B) | [Download](https://www.modelscope.cn/models/LLM-Research/Llama-3.2-1B) |
| **InternLM2.5-1.8B** | [Download](https://huggingface.co/internlm/internlm2_5-1_8b) | [Download](https://www.modelscope.cn/models/Shanghai_AI_Laboratory/internlm2_5-1_8b) |

---

## 🚀 Evaluation

We provide configuration files for easy reproduction of our results across different datasets and backbones.

### 🛥️ Standard Benchmarks

Run the following commands to fine-tune SentiLLM on standard MSA datasets:

```bash
# Fine-tune on CMU-MOSI
python main.py --config configs/finetune_mosi.yaml

# Fine-tune on CMU-MOSEI
python main.py --config configs/finetune_mosei.yaml

# Fine-tune on CH-SIMS
python main.py --config configs/finetune_chsims.yaml

# Fine-tune on CH-SIMS v2
python main.py --config configs/finetune_chsimsv2.yaml
```

### 🚢 LLM Backbone Ablation

To experiment with different LLM backbones (e.g., Gemma 2-2B, Llama-3.2-1B, InternLM2.5-1.8B) on the MOSI dataset:

```bash
# Gemma 2
python main.py --config configs/finetune_mosi_gemma2.yaml

# Llama 3.2 (1B)
python main.py --config configs/finetune_mosi_llama3.yaml

# InternLM 2.5 (1.8B)
python main.py --config configs/finetune_mosi_internlm25.yaml
```

---

## 📝 Citation

If you find our work or code useful for your research, please consider citing:

```bibtex
@article{Chen2026SemanticAlignedSA,
  title={Semantic-Aligned Structural Abstraction for Multimodal Sentiment Analysis},
  author={Wei Chen and Jun-Kai Li and Tong-Guan Wang and Hui Liu and Fei-Yue Xue and Chuan-Xiang Ma and Ying Sha},
  journal={Proceedings of the 34th ACM International Conference on Multimedia},
  year={2026},
  url={https://api.semanticscholar.org/CorpusID:290690545}
}
```

## 📧 Contact

We welcome any questions or feedback to [email]().
