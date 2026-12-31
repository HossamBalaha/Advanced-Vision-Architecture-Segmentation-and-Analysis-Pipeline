# Disclaimer

This software is provided for research and educational purposes only. The [LICENSE](LICENSE) is the
authoritative statement of the usage terms; this page explains them in plain language and adds important
domain-specific warnings.

## 1. Research Software, No Warranty

This pipeline is academic research software provided "as is", without warranty of any kind, express or
implied. While the phases are written defensively and the outputs are validated where feasible, correctness
of every output on every dataset, mask convention, hardware, and library combination is not guaranteed. You
are solely responsible for verifying any result before relying on it, and for the conclusions you draw from
it.

## 2. Not a Medical Device

Parts of this pipeline are designed for and tested on biomedical image datasets. It is a research tool only.
It is **not** a medical device, is not certified or approved by any regulatory body (for example, the FDA or
the EMA), and must **not** be used for clinical diagnosis, treatment planning, patient care, or any other
medical decision-making. In particular, the masks, overlays, error maps, and boundary agreement figures the
pipeline exports are **research artifacts, not diagnostic outputs**: a predicted segmentation, a Dice
coefficient, or a boundary F1 score is a statistical product of the trained model and the configured data,
not a clinical delineation or a clinical measurement. Any medical use requires the applicable regulatory
approval and clinical validation.

## 3. Statistical Results Are Estimates

The pipeline reports metrics, confidence intervals, bootstrap tests, significance assessments, calibration
errors, and uncertainty decompositions. These are statistical estimates conditioned on the dataset, the
seeds, and the configuration used; a statistically significant or well-calibrated-looking result is not a
proof of scientific validity. Small or noisy datasets — common in segmentation research — widen every
interval, and no reported number should be treated as a definitive benchmark without independent
verification.

## 4. Dataset and Mask Quality

Segmentation results are only as good as the masks they are trained and evaluated against. You are solely
responsible for the quality, correctness, and consistency of your datasets: the integer label-map encoding (0 as
background, positive values as classes), the pairing of image and mask basenames, the annotation
quality of the ground truth, and the appropriateness of the train/validation/test split. Pipeline features
such as the automatic class detection, the automatic dataset split, and the dataset cartography audit help
surface problems, but they cannot certify a dataset and they do not transfer responsibility for it.

## 5. Data Privacy

The pipeline processes only the local datasets you configure in `config.pytorch.yaml`; no data leaves your
machine. If your datasets contain human, medical, or otherwise sensitive data, you are responsible for the
lawful basis of processing, de-identification, and compliance with applicable privacy regulations (for
example, HIPAA or GDPR), including any obligations tied to your institutional review board or data use
agreements.

## 6. AI-Generated Code and Assistance

This repository's scripts were authored with AI assistance and must be reviewed before production use. Such
assistance is reviewed by the author, but automated tooling can introduce subtle errors that survive review.
Treat the code with the same professional skepticism you would apply to any other research code, and
validate it independently before use in publications or production.

## 7. Third-Party Components

The pipeline depends on third-party libraries and on the author's HMB Helpers Package, each governed by its
own upstream license and terms (see [ATTRIBUTION.md](ATTRIBUTION.md)). The author is not affiliated with,
endorsed by, or responsible for the third-party components. You are responsible for complying with their
licenses and for verifying that the packages and datasets you use permit your intended application.

## 8. External Links

The README and other documents link to external resources (articles, datasets, and package repositories) for
educational convenience. The author does not control those resources and is not responsible for their
content, availability, or their own terms of use.

## 9. Limitation of Liability

To the maximum extent permitted by applicable law, the author shall not be liable for any claim or damages
arising from the use, misuse, inability to use, or consequences of using this software, including any
direct, indirect, incidental, or consequential damages. See the [LICENSE](LICENSE) for the full limitation
of liability.

## 10. Contact

Questions, corrections, and permission inquiries: **h3ossam@gmail.com** or the contact information
published at [https://hossambalaha.github.io/](https://hossambalaha.github.io/).
