# Alternative Study 2 — Top-K Fusion Study

> Script: [
>
> `AltPhase2_TopKFusionStudy.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/AltPhase2_TopKFusionStudy.py)
> · Configuration: the `Fusion` section (plus `Project`, `ResourceMonitoring`, `StatisticalValidation`, and
> `Visualization`) · Prerequisites: a finished model-zoo study ({doc}`Alternative Study 1 <alt-phase-01>`).

## What it does

The fusion layer quantifies **whether an ensemble of the top architectures is worth more than the best single
one**. It resolves the top-K members of a finished model-zoo study (from `Fusion.ZooFolder`, or the newest
`UNet-ModelZoo_<Timestamp>` folder discovered under the results root), rebuilds every member from its recorded
configuration and best checkpoint, streams the split once per member, and fuses the members' **per-pixel
probability maps** with the six configured mechanisms — each learned mechanism fits on the members' Val
probability maps and every mechanism is evaluated once on the held-out Test probability maps:

| Mechanism       | Description                                                                                                                             |
|-----------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| `SoftVoting`    | Weighted arithmetic mean of the probability maps; the simplex weights are grid-searched on the Val split (`Fusion.WeightGridStep`).     |
| `HardVoting`    | Per-pixel majority vote of the member argmax maps, with summed-probability tie-breaks.                                                  |
| `GeometricMean` | Mean of the log-probabilities — consensus sharpening across the members.                                                                |
| `RankBorda`     | Borda count over each member's per-pixel class rankings.                                                                                |
| `Stacking`      | A 1×1-convolution meta-learner over the stacked (members × classes) probability channels.                                               |
| `SEAttention`   | A learned Squeeze-and-Excitation gate — a bottleneck MLP with sigmoid outputs re-scaling every member-class channel before aggregation. |

Every mechanism owns its bundle under `Fusion-<Mechanism>/`: the **fit trajectory** of the learned parameters
(`FitTrajectory.csv`), the **learned parameters** themselves (`LearnedFusionParameters.json`), its own **resource
profile**, and the complete Phase 1 Test evaluation bundle (metrics JSON, per-class metrics, the
pixel confusion matrix, the detailed predictions, and the prediction exports).

The study closes with the aggregated artifacts: the mechanism **comparison** table and figure with the
bootstrap confidence intervals of the Test mean Dice, the **sample-level McNemar-style pairwise tests against
the best individual member** (`PairwiseVsBestMember.csv`), the **member agreement matrix** (the mean per-sample
pixel IoU between the member argmax maps, `MemberAgreementMatrix.csv` / `.png`), the summary JSON, and the
plain-text interpretation.

## When to run it

After the model-zoo study — the fusion needs its top-K members. It stands outside the numbered analysis
sequence as an alternative track.

## How to run it

```bash
# Fuse the zoo's automatic top-K selection; the zoo folder is resolved from
# Fusion.ZooFolder (null = the newest UNet-ModelZoo_<Timestamp> study folder).
python AltPhase2_TopKFusionStudy.py

# Member and mechanism overrides live in the Fusion section of config.pytorch.yaml
# (ZooFolder, Members, Mechanisms, and the per-mechanism hyperparameters).
```

## Inputs

| Input                 | Source                                                                                                                   |
|-----------------------|--------------------------------------------------------------------------------------------------------------------------|
| Zoo study folder      | `Fusion.ZooFolder`, or the newest `UNet-ModelZoo_<Timestamp>` folder discovered automatically                            |
| Member configurations | The `TopKSelection.json` of the zoo (or `Fusion.Members`), each member's `ConfigUsed.yaml` and `BestModelCheckpoint.pth` |
| Dataset               | The `DataDir` directories (the same shared pipeline and loaders as the zoo)                                              |

## Outputs

The study folder layout (under `Project.ResultsRoot`, or next to the main pipeline's experiment folders when
null):

```text
Results/UNet-ModelZoo-Fusion_<Timestamp>/
 ├── Fusion-<Mechanism>/               (one bundle per evaluated mechanism)
 │   ├── FitTrajectory.csv             (the fit history of the learned parameters)
 │   ├── LearnedFusionParameters.json  (the weights / gate / stacker parameters)
 │   ├── ResourceProfile.json / ResourceLog.csv
 │   └── Test/                         (the full Phase 1 evaluation bundle: metrics JSON,
 │                                      per-class metrics, pixel confusion matrix,
 │                                      detailed predictions, and the prediction exports)
 ├── FusionComparison.csv / FusionComparison.png   (the members-versus-mechanisms comparison)
 ├── PairwiseVsBestMember.csv          (the McNemar-style pairwise tests against the best member)
 ├── MemberAgreementMatrix.csv / MemberAgreementMatrix.png
 ├── FusionSummary.json                (incl. the best-mechanism record and the study context)
 └── Interpretation.txt
```

## Configuration

The `Fusion` section carries `ZooFolder`, `Members`, `Mechanisms`, `WeightGridStep`, and the per-mechanism
hyperparameters (the `Stacking` and `SEAttention` blocks). The shared `StatisticalValidation` keys control the
bootstrap intervals of the comparison. See the {doc}`Configuration Reference <configuration>` for every entry.
