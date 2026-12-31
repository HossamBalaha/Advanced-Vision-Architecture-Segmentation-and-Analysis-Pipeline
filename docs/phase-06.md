# Phase 6 — Representation Learning Embeddings

> Script: [
>
> `Phase6_RepresentationLearningEmbeddings.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase6_RepresentationLearningEmbeddings.py)
> · Configuration: the shared analysis keys and the `Visualization` section · Prerequisites: a finished Phase 1 run
> and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 6 maps the **latent space of the trained encoder**. For every seed run of the reference experiment (the
`StatMetric`-best record of the `TargetSplit`) the phase:

1. Rebuilds the architecture from `ConfigUsed.yaml`, loads the best checkpoint, and streams the `TargetSplit`
   once.
2. Captures the **bottleneck feature map** — the deepest convolutional output before the decoder — through a
   forward hook. The bottleneck module is located by a probe pass that records the spatial size of every module
   output and resolves the deepest four-dimensional feature, so architecture-specific block names (`center`,
   `bottleneck`, `bridge`, ...) need no special cases.
3. Global-average-pools the captured map into **one embedding vector per sample**, paired with the per-sample
   Dice (computed against the loader ground truth through the Phase 1 metric block) and the dominant
   ground-truth class of the sample.
4. Projects the embeddings with **t-SNE** (perplexity `min(30, max(1, sampleCount − 1))`, PCA initialization, a
   fixed random state) into two figures — colored by the dominant class and colored by the Dice — and attempts
   an optional **UMAP** panel behind a guarded import (the panel is skipped with one console note when the
   `umap` package is missing).
5. Summarizes the cluster structure of the t-SNE space per dominant class: the mean intra-class distance, the
   mean inter-class distance, and the per-class silhouette contribution, plus the global silhouette score.

## When to run it

After the grid and Phase 2B, when you want to see whether the encoder separates the class structure of your
data — and whether the geometry of the latent space aligns with the segmentation quality (the Dice-colored
panel answers the second question directly).

## How to run it

```bash
python Phase6_RepresentationLearningEmbeddings.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)          |
| Dataset              | The `DataDir` split folders                                                        |

## Outputs

| Output                                                                                                        | Location                                |
|---------------------------------------------------------------------------------------------------------------|-----------------------------------------|
| `EmbeddingsTSNE.png` (class-colored)                                                                          | `<Exp>/<Seed>/RepresentationEmbeddings` |
| `EmbeddingsTSNEByDice.png` (Dice-colored)                                                                     | `<Exp>/<Seed>/RepresentationEmbeddings` |
| `EmbeddingsUMAP.png` (optional, when `umap` is installed)                                                     | `<Exp>/<Seed>/RepresentationEmbeddings` |
| `ClusterQuality.csv` (DominantClass, MeanIntraDistance, MeanInterDistance, SilhouetteContribution)            | `<Exp>/<Seed>/RepresentationEmbeddings` |
| `EmbeddingsSamples.csv` (SampleName, DominantClass, DominantClassLabel, Dice, TSNEComponent1, TSNEComponent2) | `<Exp>/<Seed>/RepresentationEmbeddings` |
| `EmbeddingsSummary.json`                                                                                      | `<Exp>/<Seed>/RepresentationEmbeddings` |
| `Interpretation.txt`                                                                                          | `<Exp>/<Seed>/RepresentationEmbeddings` |

## Configuration

The phase reads the shared analysis keys (`TargetSplit`, `StatMetric`, `SpecificCheckpointPath`), the shared
bootstrap seed as the fixed projection random state (`CrossStatBootstrapSeed`), and the `Visualization.Dpi`
figure resolution — no dedicated section exists for it. See the
{doc}`Configuration Reference <configuration>`.
