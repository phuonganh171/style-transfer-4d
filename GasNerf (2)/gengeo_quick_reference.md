# GenGeo: Quick Reference

## The One-Liner
"SDS for geometry, not RGB—enabling text-guided geometry generation for dynamic radiance fields."

## Why It's Novel

| What Everyone Does | What We Do |
|-------------------|------------|
| SDS on RGB renders | SDS on normal maps |
| Transfer geometry via NNFM | Generate geometry via diffusion prior |
| Need style depth map | Need only text prompt |
| Temporal consistency via matching | Temporal consistency via deformation-space regularization |

## The Core Equations

**Standard SDS (prior work):**
```
∇θ L_SDS = E[w(t) · (ε_pred - ε) · ∂I_rgb/∂θ]
```

**Our Geometry SDS:**
```
∇θ L_GeoSDS = E[w(t) · (ε_pred - ε) · ∂N_render/∂θ_deform]
```

Where N_render is the rendered normal map, and θ_deform are deformation field parameters.

**Our Temporal Consistency:**
```
L_temporal = Σ_plane ReLU(|∂D_plane/∂t| - α·|∂H_plane/∂t|)
```

Where D_plane is deformation plane, H_plane is original HexPlane, and α allows some slack (default α=2).

This says: "Deformation can change over time, but not faster than 2x the original scene dynamics."

## The Pipeline

```
Text Prompt: "angular cubist fragmented geometry"
                    ↓
        ┌──────────────────────┐
        │   Stable Diffusion   │
        │   (frozen, for SDS)  │
        └──────────┬───────────┘
                   ↓ SDS gradient
        ┌──────────────────────┐
        │    Normal Map        │
        │  (from depth render) │
        └──────────┬───────────┘
                   ↓ backprop
        ┌──────────────────────┐
        │   Depth Rendering    │
        │ (via volume render)  │
        └──────────┬───────────┘
                   ↓ backprop
        ┌──────────────────────┐
        │  Deformation Field   │ ← Temporal Loss
        │   D(x, t): R³×R → R³ │ ← Smoothness Loss
        └──────────┬───────────┘
                   ↓ applied to
        ┌──────────────────────┐
        │  Pretrained HexPlane │
        │      (frozen)        │
        └──────────────────────┘
```

## What We Keep from GAS-NeRF
- HexPlane backbone
- Deformation field concept (but restructured)
- NV3D dataset experiments
- Baseline implementations (ARF*, Ref-NPR*, S-DyRF, Geo-SRF*)

## What Changes
- NNFM → SDS (core change)
- Style image input → Text prompt input
- Temporal loss on output → Temporal loss on deformation space
- "Transfer" framing → "Generation" framing

## Key Experiments

### Main Comparison (Table 1)
| Method | Geometry | Input | RGB↓ | Depth↓ | Temporal↓ |
|--------|----------|-------|------|--------|-----------|
| ARF* | ✗ | Image | X.XX | - | X.XX |
| S-DyRF | ✗ | Image | X.XX | - | X.XX |
| Geo-SRF* | Transfer | Image | X.XX | X.XX | X.XX |
| **GenGeo** | **Generate** | **Text** | X.XX | X.XX | X.XX |

### Key Ablation (Table 2)
| Variant | Geometry Quality | Temporal Consistency |
|---------|------------------|---------------------|
| Full GenGeo | Best | Good |
| w/o temporal loss | Good | Poor (flickering) |
| w/o SDS (use NNFM) | Limited to style | Best (fixed target) |
| w/o smoothness | Noisy | Okay |

### Qualitative Figures Needed
1. **Teaser (Fig 1):** Same scene with 4 different text prompts → 4 different geometries
2. **Method Overview (Fig 2):** Pipeline diagram
3. **Comparison (Fig 3):** Ours vs baselines grid
4. **Temporal (Fig 4):** Frame difference maps showing reduced flickering
5. **Ablation (Fig 5):** Visual ablation results
6. **Text Prompts (Fig 6):** Range of prompts and resulting geometries

## Potential Reviewer Concerns & Rebuttals

**Q: "SDS on normals is just applying existing technique to new domain"**

A: "The contribution is not merely applying SDS—it's recognizing that geometry generation (vs transfer) requires fundamentally different temporal consistency treatment. Our deformation-space regularization is a novel solution to a problem that doesn't exist in transfer methods. Additionally, we demonstrate that diffusion models can effectively guide geometry stylization, which was not previously established."

**Q: "Why not use 4D video diffusion?"**

A: "4D video diffusion models (Diffusion4D, 4Diffusion) are trained on orbital videos around objects—camera moves while object moves. NV3D and real-world captures use fixed multi-view cameras, which is incompatible. Our approach uses image diffusion per-frame with principled temporal regularization, which works with standard multi-view setups."

**Q: "Temporal consistency looks similar to GAS-NeRF"**

A: "GAS-NeRF's temporal loss operates on rendered outputs and assumes a fixed target (transfer). Our temporal consistency operates on the deformation field itself and handles the unique challenge of generation where no explicit target exists. The formulation is fundamentally different—we preserve temporal structure rather than matching a target."

## Timeline Summary

| Week | Focus | Deliverable |
|------|-------|-------------|
| 1 | SDS on normals | Working SDS loss |
| 2 | Deformation field | Depth rendering with deformation |
| 3 | Temporal loss | Full loss function working |
| 4 | Integration | First full results |
| 5 | Tuning | Good results on 1 scene |
| 6 | Baselines | All baselines run |
| 7 | Metrics | Quantitative evaluation |
| 8 | Ablations | Ablation experiments |
| 9 | User study | Human evaluation |
| 10 | Writing | Paper draft |

## First Week Milestones

Day 1-2:
- [ ] Verify depth → normal conversion is differentiable
- [ ] Load Stable Diffusion, test basic SDS on a static image

Day 3-4:
- [ ] Apply SDS to a rendered normal map from HexPlane
- [ ] Verify gradients flow through normal → depth → HexPlane

Day 5-7:
- [ ] Add simple deformation (just offset, no field yet)
- [ ] Verify SDS gradient updates the deformation
- [ ] First visual result: "does the geometry change with the prompt?"

**Success Criterion for Week 1:**
A single frame where running SDS with "angular" produces visibly different geometry than "smooth".
