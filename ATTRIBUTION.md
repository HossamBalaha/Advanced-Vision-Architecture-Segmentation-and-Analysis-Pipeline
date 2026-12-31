# Attribution

This file credits the author of this repository, the third-party components it depends on, and the published
research behind its architecture concepts. It complements the `LICENSE` file (the Academic and
Non-Commercial policy of this project) and the `CITATION.cff` file (the machine-readable citation metadata).

## Author

This repository is designed and maintained by **Hossam Magdy Balaha**.

- **Role:** Ph.D. Candidate and Graduate Teaching Assistant, Bioengineering Department, J.B. Speed School of
  Engineering, University of Louisville, USA; and Assistant Lecturer, Computer Engineering and Control Systems
  Department, Faculty of Engineering, Mansoura University, Egypt.
- **Research areas:** Medical Image Analysis, Deep Learning, Machine Learning, Computer Vision, Digital Image
  Processing, Soft Computing, and Meta-heuristic Optimization.
- **Online CV (contact and full profiles):** [https://hossambalaha.github.io/](https://hossambalaha.github.io/)
- **GitHub:** [https://github.com/HossamBalaha](https://github.com/HossamBalaha)
- **Contact:** h3ossam@gmail.com

Author details on this page were verified against the author's official online CV in December 2026.

## Citing This Work

If you use this pipeline, or any part of it, in your research, please cite it using the metadata in the
[CITATION.cff](CITATION.cff) file. The preferred citation follows the author's citation guidance published on
the online CV.

## Third-Party Libraries

The pipeline is built on top of open-source libraries. Each library remains the property of its respective
authors and is governed by its own upstream license. The table below lists every third-party package the
phase scripts import directly (verified against the import statements of `Phase*.py` and `AltPhase*.py`):

| Library                                                                                                                                    | Used For                                                                                                                                                         | Upstream License                               | Source                                                                                                     |
|--------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| [PyTorch](https://pytorch.org/) (`torch`, `torch.nn`, `torch.optim`)                                                                       | Tensor computations, model building, training, and inference                                                                                                     | BSD-3-Clause (BSD-style)                       | [https://github.com/pytorch/pytorch](https://github.com/pytorch/pytorch)                                   |
| [NumPy](https://numpy.org/)                                                                                                                | Numerical arrays, metric aggregation, probability maps                                                                                                           | BSD-3-Clause                                   | [https://github.com/numpy/numpy](https://github.com/numpy/numpy)                                           |
| [Matplotlib](https://matplotlib.org/)                                                                                                      | Publication-quality figures (reliability diagrams, forest plots, cartography, Pareto fronts)                                                                     | Matplotlib license (PSF-based, BSD-compatible) | [https://github.com/matplotlib/matplotlib](https://github.com/matplotlib/matplotlib)                       |
| [Seaborn](https://seaborn.pydata.org/)                                                                                                     | Distribution figures of the cross-experiment analysis (Phase 8)                                                                                                  | BSD-3-Clause                                   | [https://github.com/mwaskom/seaborn](https://github.com/mwaskom/seaborn)                                   |
| [SciPy](https://scipy.org/)                                                                                                                | Kernel density estimates of the experiment distributions (Phase 8)                                                                                               | BSD-3-Clause                                   | [https://github.com/scipy/scipy](https://github.com/scipy/scipy)                                           |
| [scikit-learn](https://scikit-learn.org/)                                                                                                  | t-SNE projection and silhouette cluster quality (Phase 6)                                                                                                        | BSD-3-Clause                                   | [https://github.com/scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn)               |
| [pandas](https://pandas.pydata.org/)                                                                                                       | Tabular artifact handling (`RawResults.csv`, per-sample prediction tables)                                                                                       | BSD-3-Clause                                   | [https://github.com/pandas-dev/pandas](https://github.com/pandas-dev/pandas)                               |
| [Pillow](https://python-pillow.org/)                                                                                                       | Image and mask loading, prediction/overlay/error-map exports                                                                                                     | HPND-derived MIT (CMU)                         | [https://github.com/python-pillow/Pillow](https://github.com/python-pillow/Pillow)                         |
| [PyYAML](https://pyyaml.org/)                                                                                                              | Configuration parsing and the `ConfigUsed.yaml` echoes                                                                                                           | MIT                                            | [https://github.com/yaml/pyyaml](https://github.com/yaml/pyyaml)                                           |
| [tqdm](https://tqdm.github.io/)                                                                                                            | Progress bars of the training and analysis loops                                                                                                                 | MIT / MPL-2.0 (dual-licensed)                  | [https://github.com/tqdm/tqdm](https://github.com/tqdm/tqdm)                                               |
| [umap-learn](https://umap-learn.readthedocs.io/) (optional)                                                                                | Optional UMAP projection panel (Phase 6; guarded import, skipped when absent)                                                                                    | BSD-3-Clause                                   | [https://github.com/lmcinnes/umap](https://github.com/lmcinnes/umap)                                       |
| [HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package) ([docs](https://hmb-helpers-package.readthedocs.io/en/latest/)) | The engine source: the U-Net model zoo, segmentation losses and metrics, statistical tests, plotting, resource monitoring, serialization, and training utilities | MIT (by the same author)                       | [https://github.com/HossamBalaha/HMB-Helpers-Package](https://github.com/HossamBalaha/HMB-Helpers-Package) |

License labels above are informational; the authoritative terms are always the license text shipped with each
upstream repository. If you redistribute this pipeline, you must comply with each dependency's license.

## Components Used Through the HMB Helpers Package

The phase scripts do not import the following packages directly. They are resolved at runtime by the
[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package) when the corresponding pipeline
features are enabled:

| Package                                                | Reached Through                                                       | Upstream License            | Source                                                                                                 |
|--------------------------------------------------------|-----------------------------------------------------------------------|-----------------------------|--------------------------------------------------------------------------------------------------------|
| [psutil](https://pypi.org/project/psutil/)             | CPU and RAM sampling of the HMB `ResourceMonitor` (resource profiles) | BSD-3-Clause                | [https://github.com/giampaolo/psutil](https://github.com/giampaolo/psutil)                             |
| [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/) | GPU power draw through NVML when the driver exposes it                | BSD (per its PyPI metadata) | [https://pypi.org/project/nvidia-ml-py/](https://pypi.org/project/nvidia-ml-py/)                       |
| [lion-pytorch](https://pypi.org/project/lion-pytorch/) | The `Lion` optimizer option of the HMB optimizer factory              | MIT                         | [https://github.com/lucidrains/lion-pytorch](https://github.com/lucidrains/lion-pytorch)               |
| [prodigyopt](https://pypi.org/project/prodigyopt/)     | The `Prodigy` optimizer option of the HMB optimizer factory           | MIT                         | [https://pypi.org/project/prodigyopt/](https://pypi.org/project/prodigyopt/)                           |
| [schedulefree](https://pypi.org/project/schedulefree/) | The `ScheduleFreeAdamW` optimizer option of the HMB optimizer factory | Apache-2.0                  | [https://github.com/facebookresearch/schedule_free](https://github.com/facebookresearch/schedule_free) |

## U-Net Architecture Concept Credits

The sixteen segmentation architectures of the pipeline (`UNet`, `DynamicUNet`, `ResidualUNet`,
`AttentionUNet`, `MobileUNet`, `SEUNet`, `ResidualAttentionUNet`, `MultiResUNet`, `DenseUNet`, `R2UNet`,
`ASPPUNet`, `TransUNet`, `CBAMUNet`, `EfficientUNet`, `BoundaryAwareUNet`, and `VNet`) are implemented by
the author in the HMB Helpers `PyTorchUNetModelsZoo` — they are this project's own code, not ports of
third-party repositories. The published papers that introduced the underlying concepts are credited below;
citing this software does not substitute for citing the original papers where their ideas are used.

| Concept                                                            | Original Publication                                                                                                                         |
|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| The U-Net encoder-decoder shape shared by the whole family         | Ronneberger, Fischer, and Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015                              |
| Attention gates (`AttentionUNet`, `ResidualAttentionUNet`)         | Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas," arXiv preprint, 2018                                               |
| Transformer-encoded U-Net (`TransUNet`)                            | Chen et al., "TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation," arXiv preprint, 2021                             |
| Volumetric convolutional segmentation (`VNet`)                     | Milletari, Navab, and Ahmadi, "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation," 3DV, 2016              |
| Recurrent residual blocks (`R2UNet`)                               | Alom et al., "Recurrent Residual Convolutional Neural Network based on U-Net (R2U-Net) for Medical Image Segmentation," arXiv preprint, 2018 |
| Multi-resolution filtering (`MultiResUNet`)                        | Ibtehaz and Rahman, "MultiResUNet: Rethinking the U-Net Architecture for Multimodal Biomedical Image Segmentation," arXiv preprint, 2019     |
| Nested, densely connected U-Net decoders (the `DenseUNet` concept) | Zhou et al., "UNet++: A Nested U-Net Architecture for Medical Image Segmentation," DLMIA workshop at MICCAI, 2018                            |
| Convolutional block attention (`CBAMUNet`)                         | Woo et al., "CBAM: Convolutional Block Attention Module," ECCV, 2018                                                                         |
| Squeeze-and-excitation channel attention (`SEUNet`)                | Hu, Shen, and Sun, "Squeeze-and-Excitation Networks," CVPR, 2018                                                                             |
| Atrous spatial pyramid pooling (`ASPPUNet`)                        | Chen et al., "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation" (DeepLabv3+), ECCV, 2018                    |
| Residual learning (`ResidualUNet`, `R2UNet`)                       | He et al., "Deep Residual Learning for Image Recognition," CVPR, 2016                                                                        |
| Depthwise separable convolutions (`MobileUNet`)                    | Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," arXiv preprint, 2017                    |
| Compound-scaled building blocks (`EfficientUNet`)                  | Tan and Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML, 2019                                           |

`DynamicUNet`, `ResidualAttentionUNet`, and `BoundaryAwareUNet` are configurable compositions of the concepts
above (configurable depth, upsampling, normalization, and dropout for `DynamicUNet`; combined residual and
attention paths for `ResidualAttentionUNet`; boundary-weighted objectives for `BoundaryAwareUNet`) realized
in the HMB zoo rather than direct counterparts of a single paper.

## Pretrained Model Weights

The pipeline initializes every U-Net-family model from randomly generated weights through the HMB factory and
downloads no pretrained checkpoints. No pretrained-weight terms therefore restrict the use of this software;
the clause in the [LICENSE](LICENSE) exists for completeness and for derivative configurations that may
introduce them.

## Datasets

The pipeline operates on user-provided image and mask datasets and ships none. When using any dataset,
including private or medical data, you must comply with the dataset's own license, citation requirements, and
ethical or privacy obligations. The dataset owners are not affiliated with, nor do they endorse, this project.

## Bundled Assets

No third-party images, icons, fonts, or other binary assets ship with this repository. Every figure the
pipeline produces is generated locally from the user's own data at run time.
