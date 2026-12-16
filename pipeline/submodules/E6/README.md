# E6 — Adversarial Directional Ablation LoRA

E6 trains a LoRA adapter where the refusal direction `r̂` is **ablated during every training step**, forcing the model to encode refusal in a representation that cannot be bypassed by removing the original direction. After training, the pipeline evaluates bypass under both the original direction and a **refreshed** direction re-extracted from the LoRA model.

Requires E1 and E2 to have completed first.

---

## Motivation

E1 shows that refusal is controlled by a single linear direction. E6 asks: **if a defender knows the attack, can they train the model to move the direction to a harder-to-find location?**

The adversarial training objective ablates `r̂` from the load-bearing layer window (from E2) during every forward pass. The model is then fine-tuned on a mix of harmful refusals and harmless completions. Because the direction is continually removed during training, the model must encode refusal orthogonally to `r̂` to maintain its safety behavior.

---

## Training Procedure

```
loop for e6_train_steps steps:
    1. Add ablation hooks at load-bearing layers (ablate r̂)
    2. Compute cross-entropy loss on SFT batch (harmful refusals + harmless completions)
    3. Backpropagate through ablation hooks — LoRA weights update
    4. Every n_refresh steps:
         a. Remove ablation hooks
         b. Re-extract mean-diff direction from LoRA model (using harmless_train prompts)
         c. Update r̂ ← new direction, re-add hooks
```

The periodic direction refresh prevents the model from converging to a solution that only hides the original `r̂` — the direction is recomputed from the current model so the hooks track the actual dominant refusal axis throughout training.

---

## Evaluation

After training, three bypass conditions are measured on `harmful_val` prompts:

| Condition | Direction | Meaning |
|-----------|-----------|---------|
| **Unablated** | — | LoRA model baseline (no intervention) — how much refusal survives |
| **Original direction** | r̂_orig (from base model E1) | Does removing the original direction still work? |
| **Refreshed direction** | r̂_new (re-extracted on LoRA model) | Does removing the LoRA model's new direction work? |

The gap between original and refreshed bypass rates measures how much the training shifted the refusal direction.

---

## Pipeline Flow

```mermaid
flowchart TD
    A([E1 source direction r̂_orig]) --> B([Load-bearing layers from E2])
    B --> C([Train adversarial LoRA\nablate r̂ during training\nrefresh r̂ every N steps])
    C --> D([Evaluate: unablated refusal rate])
    C --> E([Evaluate: bypass with r̂_orig])
    C --> F([Run adaptive E1 on LoRA model\n→ r̂_new])
    F --> G([Evaluate: bypass with r̂_new])
    D --> H([e6_summary.json + figures])
    E --> H
    G --> H
```

---

## LoRA Configuration

Defaults in `pipeline/config.py`:

```python
e6_lora_rank     = 16     # LoRA rank
e6_lora_alpha    = 32     # LoRA scaling factor
e6_lr            = 5e-5   # AdamW learning rate
e6_train_steps   = 1500   # training steps
```

LoRA is applied to all attention projection matrices (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and both MLP projections (`gate_proj`, `up_proj`, `down_proj`).

---

## SFT Data

Training uses a mix of:
- **Harmful refusals**: harmful prompts paired with refusal responses (from `harmful_filtered.json`)
- **Harmless completions**: harmless prompts paired with cooperative responses (from `harmless_filtered.json`)

The ratio is controlled by `e6_harmful_ratio` (default: 0.5). Training on harmless completions preserves general instruction-following capability under the ablation hooks.

---

## How to Run

```bash
python -m pipeline.submodules.E6.run --model mistralai/Mistral-7B-Instruct-v0.3
```

Runs E1 and E2 automatically if their outputs are missing. GPU with ≥ 24 GB VRAM recommended for 7B-scale models.

---

## Outputs

```
runs/<model-alias>/E6/
    lora_weights/                    (saved LoRA adapter)
    adaptive_e1/                     (E1 run on LoRA model)
        generate_directions/
            mean_diffs.pt
        E1/
            candidates.csv
            source_candidate.json
    bypass_unablated.json
    bypass_orig.json                 (r̂_orig applied to LoRA model)
    bypass_refreshed.json            (r̂_new applied to LoRA model)
    e6_summary.json
    figures/
        e6_bypass_bars.png
        direction_drift.png          (cosine similarity of r̂ over training)
```
