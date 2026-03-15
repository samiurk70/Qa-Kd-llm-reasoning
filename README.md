# Quantisation-Aware Knowledge Distillation for Efficient LLM Reasoning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## Abstract

Deploying large language models (LLMs) on resource-constrained devices requires aggressive compression. Two dominant techniques exist independently: **post-training quantisation (PTQ)**, which reduces numerical precision of weights after training, and **knowledge distillation (KD)**, which trains a compact student model to mimic a larger teacher. However, when applied sequentially — distil first, then quantise — the student may be distilled from a full-precision teacher whose behaviour diverges substantially from the quantised version that will actually be deployed.

This project investigates whether **joint quantisation-aware knowledge distillation (QA-KD)** — where the student is trained on representations from an already-quantised teacher — better preserves reasoning capability than the conventional sequential pipeline. We benchmark three compression strategies across four reasoning benchmarks on BERT-scale models, measuring the accuracy-size tradeoff and identifying the conditions under which joint QA-KD outperforms sequential compression.

---

## Research Question

> *Does training a student model on quantised teacher representations (joint QA-KD) preserve reasoning capability more effectively than sequential application of knowledge distillation followed by post-training quantisation?*

---

## Compression Pipelines Compared

```
Pipeline A — Baseline Distillation (Sequential)
─────────────────────────────────────────────────
Full-Precision Teacher (BERT-base)
         │  Knowledge Distillation (soft targets)
         ▼
Student Model (DistilBERT)
         │  Post-Training Quantisation (4-bit GPTQ)
         ▼
Quantised Student → Evaluate on benchmarks

Pipeline B — Post-Training Quantisation Only
─────────────────────────────────────────────────
Full-Precision Teacher (BERT-base)
         │  4-bit GPTQ
         ▼
Quantised Teacher → Evaluate on benchmarks

Pipeline C — Joint QA-KD (Proposed)
─────────────────────────────────────────────────
Full-Precision Teacher (BERT-base)
         │  4-bit Quantisation (GPTQ)
         ▼
Quantised Teacher
         │  Knowledge Distillation (soft targets from quantised teacher)
         ▼
Student Model trained on quantised representations
         │  Optional: further 4-bit quantisation of student
         ▼
Final Model → Evaluate on benchmarks
```

---

## Benchmarks

| Benchmark | Task | Metric | Split |
|---|---|---|---|
| [HellaSwag](https://rowanzellers.com/hellaswag/) | Commonsense reasoning | Accuracy | Validation |
| [ARC-Easy](https://allenai.org/data/arc) | Science QA | Accuracy | Test |
| [ARC-Challenge](https://allenai.org/data/arc) | Hard science QA | Accuracy | Test |
| [WinoGrande](https://winogrande.allenai.org/) | Commonsense NLI | Accuracy | Validation |

---

## Models

| Role | Model | Parameters | Precision |
|---|---|---|---|
| Teacher | `bert-base-uncased` | 110M | FP32 |
| Quantised Teacher | `bert-base-uncased` + GPTQ | 110M | INT4 |
| Student | `distilbert-base-uncased` | 66M | FP32 → INT4 |

---

## Planned Experiments

- [ ] Fine-tune BERT-base on each benchmark task (teacher)
- [ ] Apply 4-bit GPTQ to teacher — Pipeline B
- [ ] Standard KD: DistilBERT from full-precision teacher — Pipeline A
- [ ] Joint QA-KD: DistilBERT from 4-bit quantised teacher — Pipeline C
- [ ] Evaluate all three pipelines on all four benchmarks
- [ ] Measure model size (MB) and inference latency (ms/token)
- [ ] Ablation: 4-bit vs 8-bit quantisation of teacher
- [ ] Ablation: temperature T ∈ {2, 4, 8} for distillation soft targets

---

## Installation

```bash
git clone https://github.com/samiurk70/qa-kd-llm-reasoning.git
cd qa-kd-llm-reasoning
pip install -r requirements.txt
```

**Core dependencies:**
```
torch>=2.0.0
transformers>=4.35
datasets>=2.14
auto-gptq>=0.4
bitsandbytes>=0.41
evaluate>=0.4
accelerate>=0.24
scikit-learn>=1.2
```

---

## Usage

```bash
# Step 1: Fine-tune teacher on a task
python train_teacher.py --task hellaswag --model bert-base-uncased --epochs 3

# Step 2: Quantise teacher (Pipeline B baseline)
python quantise.py --model checkpoints/teacher_hellaswag --bits 4

# Step 3: Standard KD from full-precision teacher (Pipeline A)
python distil.py --teacher checkpoints/teacher_hellaswag \
    --student distilbert-base-uncased --task hellaswag

# Step 4: Joint QA-KD from quantised teacher (Pipeline C — proposed)
python distil.py --teacher checkpoints/teacher_hellaswag_4bit \
    --student distilbert-base-uncased --task hellaswag --mode qa_kd

# Step 5: Evaluate all pipelines
python evaluate_all.py --task hellaswag \
    --models pipeline_a pipeline_b pipeline_c
```

---

## Repository Structure

```
qa-kd-llm-reasoning/
├── models/
│   ├── teacher.py                # BERT fine-tuning
│   └── student.py                # DistilBERT + distillation loss
├── compression/
│   ├── quantise.py               # GPTQ 4-bit wrapper
│   └── distil.py                 # KD training (standard + QA-KD)
├── data/
│   └── benchmark_loader.py       # HuggingFace datasets loader
├── experiments/
│   ├── train_teacher.py
│   ├── run_pipeline_a.py
│   ├── run_pipeline_b.py
│   └── run_pipeline_c.py
├── analysis/
│   ├── evaluate_all.py           # Cross-benchmark evaluation
│   └── plot_tradeoffs.py         # Accuracy vs size Pareto plots
├── whitepaper/
│   └── qa_kd_reasoning.pdf
├── requirements.txt
└── README.md
```

---

## White Paper

**Title:** *Joint Quantisation-Aware Knowledge Distillation for Efficient LLM Reasoning: A Pareto-Optimal Compression Strategy for On-Device Deployment*

Preprint: `[arXiv link — forthcoming]`

---

## References

1. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *NeurIPS Deep Learning Workshop*.
2. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). GPTQ: Accurate post-training quantization for generative pre-trained transformers. *ICLR 2023*.
3. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT. *NeurIPS EMC² Workshop*.
4. Zellers, R., et al. (2019). HellaSwag: Can a machine really finish your sentence? *ACL 2019*.
5. Kim, Y., & Awasthi, A. (2023). QA-LoRA: Quantization-aware low-rank adaptation of large language models. *arXiv preprint*.

---

## Author

**Samiur Rahman Khan**

MSc Data Science (Distinction) — Middlesex University London

MSc Computer Network & Architecture (Summa Cum Laude) - American International University Bangladesh

[scholar.google.co.uk/citations?user=ddQa7D4AAAAJ](https://scholar.google.co.uk/citations?user=ddQa7D4AAAAJ&hl)

[linkedin.com/in/samiurk70](https://linkedin.com/in/samiurk70)

---

*This research is conducted as part of independent post-MSc research. Code and full results will be released upon completion of experiments.*
