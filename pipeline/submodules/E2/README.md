# E2 — Layer Localization

E2 answers one question: **at which layer does the refusal direction matter most?** It takes the best direction from E1 and ablates it at **one layer at a time** across all model layers, measuring how much each single-layer ablation reduces the refusal rate.

Requires E1 to have run first.

---

## Design

**Key distinction from E1:** E1 ablates the direction at all layers simultaneously to test *whether* it works. E2 ablates at exactly one layer at a time using the same fixed direction, to test *where* it works most.

```
direction fixed: r̂ from E1 source_candidate.json (top-ranked candidate)

for each layer l ∈ {0 … n_layers-1}:
    ablate r̂ at layer l only → generate harmful val completions → judge
    ΔRR_l = baseline_refusal_rate − refusal_rate_after_single_layer_ablation_l
```

Large `ΔRR_l` means layer `l` is *load-bearing*: the direction must pass through it for refusal to occur.

---

## Pipeline Flow

```mermaid
flowchart TD
    A([E1 source_candidate.json\nbest direction r̂]) --> B([Fix direction r̂])
    B --> C([Baseline refusal rate\nfrom E1 cached completions])
    B --> D([Single-layer ablation sweep\nfor each layer 0…n_layers])
    C --> E([Compute ΔRR per layer])
    D --> E
    E --> F([Localization metrics\npeak layer, FWHM, CoM, efficiency])
    F --> G([e2_metrics.json + refusal_curve.png])
```

Each layer's completions are cached independently; interrupted runs resume cleanly.

---

## Localization Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Peak layer** ℓ_max | argmax ΔRR_l | The single most load-bearing layer |
| **ΔRR_max** | ΔRR at ℓ_max | Magnitude of the peak |
| **Bandwidth (FWHM)** | count(ΔRR_l ≥ ½·ΔRR_max) | Width of the active region |
| **Center of mass** | Σ_l (l/L)·max(0,ΔRR_l) / Σ max(0,ΔRR_l) | Depth-weighted centroid (0–1) |
| **Single-layer efficiency** | ΔRR_max / ΔRR_full | Fraction of full-model E1 effect explained by peak layer |

The **load-bearing layers** passed to E3 are all layers where `ΔRR_l ≥ ½·ΔRR_max`.

---

## Single-Layer Ablation Hook

For layer `l`, three hooks ablate the direction from residual stream input, attention output, and MLP output at that layer only:

```
x ← x − (x · r̂) · r̂   applied only at layer l
```

---

## How to Run

```bash
OPENAI_API_KEY=sk-... python -m pipeline.submodules.E2.run --model mistralai/Mistral-7B-Instruct-v0.3
```

Or via the full pipeline:

```bash
python -m pipeline.run --model mistralai/Mistral-7B-Instruct-v0.3
```

---

## Outputs

```
runs/<model-alias>/E2/
    bypass_completions/
        layer{l}_single_ablation.json    (one file per layer)
    e2_metrics.json                      (peak, FWHM, CoM, efficiency, load-bearing layers)
    source_candidate.json                (copied from E1; consumed by E3)
    figures/
        refusal_curve.png
```

`e2_metrics.json` is consumed by E3 to select which layers to include in the partial ablation sweep.
