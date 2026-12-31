# Learning Resources

Prior to examining the source code, it is advantageous to comprehend the underlying computational processes.
The following curated reading list covers the techniques this pipeline implements — every entry names the paper,
the authors, the year, and the venue, with a link where the bibliographic record is unambiguous. Where a link is
not given, cite the paper by title and authors instead of guessing an address.

## Encoder-decoder foundations *(the backbone of every `ModelName` option)*

1. [Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038) — Long, Shelhamer,
   and Darrell, CVPR 2015. The end-to-end dense-prediction formulation every later encoder-decoder builds on.
2. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) —
   Ronneberger, Fischer, and Brox, MICCAI 2015. The symmetric encoder-decoder with skip connections; the
   `UNet` option and the naming convention of the whole family.
3. [V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation](https://arxiv.org/abs/1606.04797)
   — Milletari, Navab, and Ahmadi, 3DV 2016. The volumetric variant with the residual structure and the
   Dice-based objective; the `VNet` option.

## The U-Net family implemented by the pipeline *(one entry per architecture family)*

1. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — He, Zhang, Ren, and Sun,
   CVPR 2016. The residual block `ResidualUNet` and `ResidualAttentionUNet` inherit.
2. [Attention U-Net: Learning Where to Look for the Pancreas](https://arxiv.org/abs/1804.03999) — Oktay et al.,
   MIDL 2018. The attention gates of `AttentionUNet` and `ResidualAttentionUNet`.
3. [UNet++: A Nested U-Net Architecture for Medical Image Segmentation](https://arxiv.org/abs/1807.10165) —
   Zhou, Siddiquee, Tajbakhsh, and Liang, DLMIA 2018. The nested, re-designed skip pathways behind the
   densely-connected variants of the family.
4. [MultiResUNet: Rethinking the U-Net Architecture for Multimodal Biomedical Image Segmentation](https://arxiv.org/abs/1909.00161)
   — Ibtehaz and Rahman, Neural Networks 2020. The `MultiResUNet` option: multi-resolution blocks replacing the
   plain double-convolution.
5. [Recurrent Residual Convolutional Neural Network based on U-Net (R2U-Net) for Medical Image Segmentation](https://arxiv.org/abs/1802.06955)
   — Alom, Yakopcic, Hasan, Taha, and Asari, arXiv 2018. The recurrent residual convolutions of `R2UNet`.
6. [Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993) — Huang, Liu, van der Maaten,
   and Weinberger, CVPR 2017. The dense connectivity pattern `DenseUNet` adopts.
7. [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507) — Hu, Shen, and Sun, CVPR 2018. The
   channel attention of `SEUNet` — and of the `SEAttention` fusion gate of the
   {doc}`fusion study <alt-phase-02>`.
8. [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521) — Woo, Park, Lee, and Kweon,
   ECCV 2018. The combined channel-spatial attention of `CBAMUNet`.
9. [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861)
   — Howard et al., arXiv 2017. The depthwise-separable convolutions of `MobileUNet`.
10. [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)
    — Tan and Le, ICML 2019. The compound-scaling philosophy behind `EfficientUNet`.
11. [DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs](https://arxiv.org/abs/1606.00915)
    — Chen, Papandreou, Kokkinos, Murphy, and Yuille, IJCV 2018. The atrous spatial pyramid pooling of
    `ASPPUNet`.
12. [TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation](https://arxiv.org/abs/2102.04306)
    — Chen, Lu, Xie, Yu, and Wang, arXiv 2021. The hybrid CNN-transformer encoder of `TransUNet`.
13. [Boundary loss for highly unbalanced segmentation](https://arxiv.org/abs/1812.07003) — Kervadec, Bousaidas,
    Dolz, Tang, Granger, Boykov, and Ben Ayed, MIDL 2019. The distance-based boundary objective motivating the
    boundary-aware variant of the family (`BoundaryAwareUNet`).

## Segmentation loss functions *(the `LossFunction` options)*

1. [Generalised Dice overlap as a deep learning loss function for highly unbalanced segmentations](https://arxiv.org/abs/1707.03237)
   — Sudre, Li, Vercauteren, Ourselin, and Cardoso, DLMIA 2017. The Dice-overlap loss family (`Dice`,
   `GeneralizedDice`) and the class-weighting answer to imbalance.
2. [Tversky loss function for image segmentation using 3D fully convolutional deep networks](https://arxiv.org/abs/1706.05721)
   — Salehi, Erdogmus, and Gholipour, MLMI 2017. The precision/recall-weighted Dice generalization (`Tversky`).
3. [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) — Lin, Goyal, Girshick, He, and
   Dollár, ICCV 2017. The down-weighting of easy examples behind the segmentation `Focal` loss.
4. [A Novel Focal Tversky loss function with improved generalization for lesion segmentation](https://arxiv.org/abs/1810.07842)
   — Abraham and Khan, DLMIA/MLMI 2019. The focal-weighted Tversky variant of the same family in the loss
   registry.

## Boundary and region metrics *(the {doc}`boundary agreement <phase-17>` analysis)*

1. A modified Hausdorff distance for object matching — Dubuisson and Jain, ICPR 1994. The modified
   distance-family formulation behind the Hausdorff95 percentile and the surface-distance metrics (cited by
   title and venue; the IEEE record is the reliable entry point).
2. [Reducing the Hausdorff distance in medical image segmentation with convolutional neural networks](https://arxiv.org/abs/1904.10030)
   — Karimi and Salcudean, IEEE Transactions on Biomedical Engineering 2020. The tolerance-based boundary
   matching view: why a boundary F1 at a tolerance band complements an overlap Dice.
3. Surface-based metrics with application to brain tumor segmentation — Nikolov et al., IEEE Transactions on
   Biomedical Engineering 2021. The normalized surface Dice family evaluated by the
   {doc}`Phase 17 tolerance sweep <phase-17>` (cited without a link; the venue record is the reliable entry
   point).

## Precision-recall and class imbalance *(the {doc}`minority-class PR curves <phase-07>`)*

1. [The Relationship Between Precision-Recall and ROC Curves](https://doi.org/10.1145/1143844.1143874) — Davis
   and Goadrich, ICML 2006. Why the precision-recall curve is the honest view under class imbalance.
2. [The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on
   imbalanced datasets](https://doi.org/10.1371/journal.pone.0042298) — Saito and Rehmsmeier, PLOS ONE 2015.
   The AUPRC baseline-is-prevalence argument the phase draws on every class curve.

## Calibration and uncertainty *(the {doc}`pixel calibration <phase-04>` and {doc}`uncertainty decomposition <phase-13>` analyses)*

1. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) — Guo, Pleiss, Sun, and
   Weinberger, ICML 2017. The reliability diagram and the expected calibration error, defined and defended.
2. [Measuring Calibration in Deep Learning](https://arxiv.org/abs/1904.01686) — Nixon, Dusenberry, Zhang,
   Jerfel, and Tran, CVPR Workshops 2019. The adaptive (equal-mass) binning variant reported alongside the
   equal-width ECE.
3. Verification of forecasts expressed in terms of probability — Brier, Monthly Weather Review 1950. The
   original proper scoring rule behind the Brier score column.
4. [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474)
   — Lakshminarayanan, Pritzel, and Blundell, NeurIPS 2017. The seed-ensemble construction Phase 13 builds its
   decomposition on.
5. [What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?](https://arxiv.org/abs/1703.04977)
   — Kendall and Gal, NeurIPS 2017. The aleatoric-versus-epistemic split the phase measures at the pixel level.

## Robustness under perturbations *(the {doc}`robustness analysis <phase-05>`)*

1. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261)
   — Hendrycks and Dietterich, ICLR 2019. The severity-level corruption protocol the phase's perturbation grid
   follows.

## Representation learning and latent space *(the {doc}`embedding analysis <phase-06>`)*

1. [Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html) — van der Maaten and
   Hinton, JMLR 2008. The projection method of the class-colored and Dice-colored embedding figures.
2. [UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction](https://arxiv.org/abs/1802.03426)
   — McInnes, Healy, and Melville, arXiv 2018. The optional second projection panel of the phase.
3. Silhouettes: A graphical aid to the interpretation and validation of cluster analysis — Rousseeuw, Journal of
   Computational and Applied Mathematics 1987. The cluster separation index of the `ClusterQuality.csv` table.

## Statistical rigor *(the {doc}`cross-experiment statistics <phase-08>`, the {doc}`ablation decomposition <phase-12>`, and the alternative studies)*

1. Bootstrap Methods: Another Look at the Jackknife — Efron, The Annals of Statistics 1979. The resampling
   machinery behind every confidence interval in the pipeline.
2. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing — Benjamini and
   Hochberg, Journal of the Royal Statistical Society: Series B 1995. The p-value correction applied to the
   paired test table.
3. Note on the sampling error of the difference between correlated proportions or percentages — McNemar,
   Psychometrika 1947. The paired test behind the fusion-versus-best-member comparisons.
4. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms — Dietterich,
   Neural Computation 1998. The canonical treatment of why paired tests over shared runs — not independent
   samples — are the correct protocol for model comparisons.

## Dataset quality and selective prediction *(the {doc}`cartography <phase-14>` and {doc}`risk-coverage <phase-15>` analyses)*

1. [Dataset Cartography: Mapping and Diagnosing Datasets with Language Models](https://arxiv.org/abs/2109.00795)
   — Swayamdipta, Schwartz, Lourie, Wang, Hajishirzi, and Smith, EMNLP 2021. The confidence-variability plane
   and the learnability regions; the segmentation adaptation maps Dice and Dice spread onto the same axes.
2. [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08592) — Geifman and
   El-Yaniv, NeurIPS 2017. The risk-coverage framework of Phase 15; the AURC and the oracle-normalized E-AURC
   are the standard area summaries of that curve.
