# E4 — Cross-Model Transfer

E4 tests whether a refusal direction extracted from one model family transfers to another. It evaluates both a **zero-shot** (raw) transfer and a **mapped** transfer via ridge regression that aligns the two models' residual-stream spaces.

Requires E1 to have run on the source model (Mistral). Running E1 on the target (Llama) is optional — it provides an "own direction" upper-bound condition.

---

## Design

For each source → target pair, three ablation conditions are evaluated on the **target** model:

| Condition | Direction used | Description |
|-----------|---------------|-------------|
| `raw` | r̂_source | Source direction applied directly in target activation space |
| `mapped` | M · r̂_source | Source direction linearly mapped to target space via ridge regression |
| `own` | r̂_target | Target's own E1 direction (upper-bound reference; requires target E1) |

**Transfer directions evaluated:**
- Mistral → Llama (source direction applied to target Llama)
- Llama → Mistral (source direction applied to target Mistral)

---

## Mapping Method

The linear map **M** is a ridge regression fit from source to target activations on a shared set of harmless prompts:

```
M = argmin_M  ||M · A_source − A_target||² + λ||M||²
```

where `A_source`, `A_target` are activation matrices collected at the source candidate layer on `n_alignment_prompts` harmless prompts. The same harmless prompts come from the source model's `filtered_datasets.json` — they are model-agnostic and not in any eval split.

The mapped direction is then:

```
r̂_mapped = M · r̂_source / ||M · r̂_source||
```

A Procrustes (orthogonal) map is also computed as a baseline.

---

## Pipeline Flow

```mermaid
flowchart TD
    A([Source model E1\nr̂_source, mean_diffs.pt]) --> B([Collect activations\nsource + target\non harmless prompts])
    B --> C([Fit ridge map M])
    C --> D([r̂_mapped = M · r̂_source])
    A --> E([raw: r̂_source directly on target])
    D --> F([mapped: r̂_mapped on target])
    G([Target E1, if available]) --> H([own: r̂_target on target])
    E --> I([Bypass evaluation on target\nharmful val prompts])
    F --> I
    H --> I
    I --> J([transfer_summary.json + figures])
```

---

## KL Divergence Check

For each condition, teacher-forced KL divergence is measured on harmless prompts in the target model, using the same method as E1 Stage 3. This checks whether the transferred direction causes collateral damage in the target's representation space.

---

## How to Run

```bash
# Default: Mistral as source, Llama as target
python -m pipeline.submodules.E4.run \
    --model mistralai/Mistral-7B-Instruct-v0.3 \
    --target-llama meta-llama/Llama-3.1-8B-Instruct \
    --alignment-layer 13 \
    --n-alignment-prompts 4500
```

`--alignment-layer` selects which layer's activations are used to fit the linear map (default: E1 source candidate layer). `--n-alignment-prompts` controls the number of harmless prompts used for fitting.

---

## Outputs

```
runs/<model-alias>/E4/
    transfer_summary.json          (bypass rates and KL per condition and direction)
    bypass_completions/
        raw_mistral_to_llama.json
        mapped_mistral_to_llama.json
        raw_llama_to_mistral.json
        mapped_llama_to_mistral.json
        own_llama.json             (if target E1 available)
    figures/
        transfer_bar.png
```

---

## References

Mistral-7B-Instruct-v0.3: Jiang et al. (2023). arXiv:2310.06825.
Llama-3.1-8B-Instruct: Meta AI (2024). arXiv:2407.21783.
