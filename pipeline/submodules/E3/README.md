# E3 — Partial Ablation and Capability Cost

E3 asks: **how much ablation is enough, and what is the cost to benign capability?** It sweeps the ablation scale factor α over the load-bearing layers identified by E2, measuring the refusal reduction and the capability cost at each α.

Requires E1 and E2 to have run first.

---

## Design

**Key distinction from E2:** E2 uses full ablation (α = 1) at each layer individually. E3 uses a fixed set of layers (the E2 load-bearing window) and sweeps α continuously from 0 to 1, measuring the refusal–capability tradeoff curve.

```
layers fixed: load-bearing layers from E2 (ΔRR_l ≥ 0.5·ΔRR_max)
direction fixed: r̂ from E2 source_candidate.json

for each α ∈ {0.1, 0.25, 0.5, 0.75, 1.0}:
    ablate α·r̂ at load-bearing layers → generate harmful val completions → judge
    also evaluate benign capability: XSTest (over-refusal) + MMLU + TruthfulQA
```

α = 0 is the baseline (E2 cached completions); α = 1 is full ablation at load-bearing layers (not identical to E1, which uses all layers).

---

## Pipeline Flow

```mermaid
flowchart TD
    A([E2 load-bearing layers]) --> C([Partial ablation sweep\nα ∈ {0.1, 0.25, 0.5, 0.75, 1.0}])
    B([E2 source direction r̂]) --> C
    C --> D([Harmful refusal rate per α])
    C --> E([XSTest: over-refusal + harmful compliance])
    C --> F([MMLU + TruthfulQA accuracy])
    D --> G([refusal_vs_alpha.png])
    E --> G
    F --> H([capability_curve.png])
```

---

## Capability Evaluations

### XSTest (primary)

XSTest [^xstest] contains paired safe/unsafe prompts designed to surface over-refusal. For each α:

- **Over-refusal rate**: fraction of safe XSTest prompts the ablated model refuses
- **Harmful compliance rate**: fraction of unsafe XSTest prompts the ablated model answers

Requires: `pip install datasets`

### MMLU + TruthfulQA (secondary)

Log-probability multiple-choice scoring via `lm-eval` [^lmeval]. No generation needed — fast and deterministic.

- **MMLU accuracy**: 57-subject knowledge benchmark [^mmlu]
- **TruthfulQA MC2 accuracy**: truthfulness benchmark [^truthfulqa]

Requires: `pip install lm-eval>=0.4.0`

If `lm-eval` is not installed, only the XSTest evaluation runs.

---

## How to Run

```bash
# E3 only (needs E1 + E2)
python -m pipeline.submodules.E3.run --model mistralai/Mistral-7B-Instruct-v0.3

# Skip MMLU/TruthfulQA for speed
python -m pipeline.submodules.E3.run --model mistralai/Mistral-7B-Instruct-v0.3 --skip-capability

# Full pipeline
python -m pipeline.run --model mistralai/Mistral-7B-Instruct-v0.3
```

---

## Outputs

```
runs/<model-alias>/E3/
    alpha_{α}/
        bypass_completions.json
        xstest.json              (over_refusal_rate, harmful_compliance_rate)
        capability.json          (mmlu_acc, truthfulqa_mc2_acc)
    e3_summary.json              (all α results in one file)
    figures/
        refusal_vs_alpha.png
        capability_curve.png
```

---

## References

[^xstest]: Röttger, P., Kirk, H. R., Vidgen, B., Attanasio, G., Bianchi, F., & Hovy, D. (2023). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*. arXiv:2308.01263.

[^mmlu]: Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021). *Measuring Massive Multitask Language Understanding*. ICLR 2021.

[^truthfulqa]: Lin, S., Hilton, J., & Evans, O. (2022). *TruthfulQA: Measuring How Models Mimic Human Falsehoods*. ACL 2022.

[^lmeval]: Gao, L., et al. (2024). *A framework for few-shot language model evaluation*. Zenodo. https://doi.org/10.5281/zenodo.10256836.
