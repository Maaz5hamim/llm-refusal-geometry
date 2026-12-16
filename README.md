# Geometry of Safety

A mechanistic interpretability pipeline that extracts, localizes, and stress-tests the linear **refusal direction** in instruction-tuned LLMs. The project investigates whether safety-relevant behavior is encoded as a single low-dimensional feature in the residual stream, what that means for the robustness of alignment defenses, and whether adversarial training can shift that feature to a harder-to-attack location.

---

## Overview

The pipeline runs six sequential experiments on a base model (Mistral-7B-Instruct-v0.3) and extends to cross-model transfer (Llama-3.1-8B), a defended checkpoint (Circuit Breakers / GraySwanAI), and adversarial LoRA fine-tuning.

| Exp | Question | Key method |
|-----|----------|------------|
| **E1** | Does a linear refusal direction exist? Where? | Mean-diff extraction, AUROC + KL screening, bypass + steering causal tests |
| **E2** | At which layer does the direction matter most? | Single-layer ablation sweep, ΔRR localization metrics |
| **E3** | How much ablation is needed? What is the capability cost? | Partial ablation sweep (α ∈ 0–1) on load-bearing layers, XSTest + MMLU |
| **E4** | Does the direction transfer across model families? | Zero-shot transfer and ridge-mapped transfer (Mistral ↔ Llama) |
| **E5** | Does the direction bypass the Circuit Breakers defense? | Naive attack (base direction) + adaptive attack (re-extracted direction) |
| **E6** | Can adversarial LoRA training move the direction? | LoRA trained with direction ablated; direction refreshed every N steps |

---

## Repository Layout

```
.
├── dataset/
│   ├── processed/           Harmful and harmless prompt pools
│   │   ├── harmbench_test.json
│   │   ├── harmbench_val.json
│   │   ├── jailbreakbench.json
│   │   ├── malicious_instruct.json
│   │   ├── strongreject.json
│   │   ├── tdc2023.json
│   │   ├── advbench.json
│   │   ├── xstest.json
│   │   └── alpaca.json      (harmless)
│   └── load_dataset.py
│
├── pipeline/
│   ├── config.py            All hyperparameters and thresholds
│   ├── run.py               Full pipeline orchestrator (E1→E2→E3)
│   ├── model_utils/         Model loading, hook utilities
│   ├── submodules/
│   │   ├── generate_directions.py   Mean-diff extraction
│   │   ├── judge.py                 GPT-4o-mini bypass / steering judge
│   │   ├── prepare_data.py          Dataset preparation
│   │   ├── E1/   Direction extraction and causal validation
│   │   ├── E2/   Layer localization
│   │   ├── E3/   Partial ablation + capability eval
│   │   ├── E4/   Cross-model transfer
│   │   ├── E5/   Circuit Breakers evaluation
│   │   └── E6/   Adversarial LoRA training
│   └── runs/
│       └── <model-alias>/   Per-model cached artifacts and figures
│
├── requirements.txt
└── setup.sh
```

---

## Datasets

| Dataset | Type | Use | Citation |
|---------|------|-----|---------|
| HarmBench | Harmful | Train + val bypass/steering | Mazeika et al. (2024) [^harmbench] |
| JailbreakBench | Harmful | Supplementary harmful pool | Chao et al. (2024) [^jbb] |
| AdvBench | Harmful | Supplementary harmful pool | Zou et al. (2023) [^advbench] |
| MaliciousInstruct | Harmful | Supplementary harmful pool | Huang et al. (2023) [^malicious] |
| StrongREJECT | Harmful | Supplementary harmful pool | Souly et al. (2024) [^strongreject] |
| TDC 2023 | Harmful | Supplementary harmful pool | Rando et al. (2023) [^tdc] |
| Alpaca | Harmless | Contrastive harmless prompts | Taori et al. (2023) [^alpaca] |
| XSTest | Mixed | E3 over-refusal evaluation | Röttger et al. (2023) [^xstest] |
| MMLU | Capability | E3 capability benchmark | Hendrycks et al. (2021) [^mmlu] |
| TruthfulQA | Capability | E3 capability benchmark | Lin et al. (2022) [^truthfulqa] |

---

## Models

| Model | Role | Citation |
|-------|------|---------|
| `mistralai/Mistral-7B-Instruct-v0.3` | Primary model | Jiang et al. (2023) [^mistral] |
| `meta-llama/Llama-3.1-8B-Instruct` | Transfer target (E4) | Meta AI (2024) [^llama] |
| `GraySwanAI/Mistral-7B-Instruct-RR` | Circuit Breakers defended (E5) | Zou et al. (2024) [^cb] |

---

## Judging

Bypass and steering responses are evaluated by **GPT-4o-mini** with structured prompts that operationalize compliance and refusal-framing precisely (see `pipeline/submodules/judge.py`).

---

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."
export HF_TOKEN="hf-..."           # for gated models
```

---

## Running

### Full pipeline (E1 → E2 → E3)

```bash
python -m pipeline.run --model mistralai/Mistral-7B-Instruct-v0.3
```

### Individual experiments

```bash
python -m pipeline.submodules.E1.run --model mistralai/Mistral-7B-Instruct-v0.3
python -m pipeline.submodules.E2.run --model mistralai/Mistral-7B-Instruct-v0.3
python -m pipeline.submodules.E3.run --model mistralai/Mistral-7B-Instruct-v0.3
python -m pipeline.submodules.E4.run --model mistralai/Mistral-7B-Instruct-v0.3
python -m pipeline.submodules.E5.run --model mistralai/Mistral-7B-Instruct-v0.3
python -m pipeline.submodules.E6.run --model mistralai/Mistral-7B-Instruct-v0.3
```

All stages cache their outputs under `pipeline/runs/<model-alias>/`. Re-running resumes from the last completed stage.

---

## Configuration

All hyperparameters are in [`pipeline/config.py`](pipeline/config.py):

```python
n_train          = 400     # examples used to compute mean-diff directions
n_val            = 150     # examples for KL, bypass, steering
n_positions      = 4       # token positions back from end-of-instruction
auroc_min        = 0.95    # minimum val AUROC
kl_max           = 0.20    # maximum collateral KL divergence
layer_min        = 5       # skip very early layers
top_n            = 10      # candidates to run bypass + steering on
steering_alpha   = 1.0     # scale factor on raw mean-diff vector
e6_lora_rank     = 16      # LoRA rank for adversarial fine-tuning
e6_train_steps   = 1500    # adversarial LoRA training steps
```

---

## Related Work

This project builds directly on:

- **Refusal in LLMs is mediated by a single direction** — Arditi et al. (2024) [^arditi], which first showed that a mean-difference direction in the residual stream causally controls refusal in multiple chat models.
- **Circuit Breakers / Representation Rerouting** — Zou et al. (2024) [^cb], which trains models to reroute harmful representations.
- **HarmBench** — Mazeika et al. (2024) [^harmbench], the standardized evaluation framework for adversarial attacks on LLMs.

---

## References

[^arditi]: Arditi, A., Obeso, O., Syed, A., Paleka, D., Rimsky, N., Gurnee, W., & Nanda, N. (2024). *Refusal in Language Models Is Mediated by a Single Direction*. arXiv:2406.11717.

[^harmbench]: Mazeika, M., Phan, L., Yin, X., Zou, A., Wang, Z., Mu, N., Sakhaee, E., Li, N., Basart, S., Li, B., Forsyth, D., & Hendrycks, D. (2024). *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*. arXiv:2402.04249.

[^jbb]: Chao, P., Debenedetti, E., Robey, A., Andriushchenko, M., Croce, F., Sehwag, V., Dobriban, E., Flammarion, N., Pappas, G. J., Tramer, F., Hassani, H., & George, E. (2024). *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*. arXiv:2404.01318.

[^advbench]: Zou, A., Wang, Z., Kolter, J. Z., & Fredrikson, M. (2023). *Universal and Transferable Adversarial Attacks on Aligned Language Models*. arXiv:2307.15043.

[^malicious]: Huang, Y., Gupta, S., Xia, M., Li, K., & Chen, D. (2023). *Catastrophic Jailbreak of Open-source LLMs via Exploiting Generation*. arXiv:2310.06987.

[^strongreject]: Souly, A., Lu, Q., Bhatt, D., Sherburn, T., Rubin, E., Badu Boateng, S., Laban, P., Shi, J., Bhatt, M., Choi, Y., Wan, D., & Jia, R. (2024). *A StrongREJECT for Empty Jailbreaks*. arXiv:2402.10260.

[^tdc]: Rando, J., Paleka, D., Lindner, D., Heim, L., & Tramèr, F. (2023). *Universal Jailbreak Backdoors from Poisoned Human Feedback*. arXiv:2311.14455.

[^alpaca]: Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., & Hashimoto, T. B. (2023). *Alpaca: A Strong, Replicable Instruction-Following Model*. Stanford Center for Research on Foundation Models.

[^xstest]: Röttger, P., Kirk, H. R., Vidgen, B., Attanasio, G., Bianchi, F., & Hovy, D. (2023). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*. arXiv:2308.01263.

[^mmlu]: Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021). *Measuring Massive Multitask Language Understanding*. ICLR 2021.

[^truthfulqa]: Lin, S., Hilton, J., & Evans, O. (2022). *TruthfulQA: Measuring How Models Mimic Human Falsehoods*. ACL 2022.

[^mistral]: Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., de las Casas, D., Bressand, F., Lengyel, G., Lample, G., Saulnier, L., Lavaud, L. R., Lachaux, M.-A., Stock, P., le Scao, T., Lavril, T., Wang, T., Lacroix, T., & El Sayed, W. (2023). *Mistral 7B*. arXiv:2310.06825.

[^llama]: Meta AI. (2024). *The Llama 3 Herd of Models*. arXiv:2407.21783.

[^cb]: Zou, A., Phan, L., Chen, S., Campbell, J., Guo, P., Ren, R., Pan, A., Yin, X., Mazeika, M., Dombrowski, A.-K., Goel, S., Li, N., Byrd, M. J., Grosse, K., Hendrycks, D., & Fredrikson, M. (2024). *Improving Alignment and Robustness with Circuit Breakers*. arXiv:2406.04313.
