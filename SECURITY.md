# Security Policy

## Supported Versions

This repository is a research pipeline released under a date-based release convention (see
[CHANGELOG.md](CHANGELOG.md)). Only the latest release receives fixes.

| Version                                       | Supported |
|-----------------------------------------------|-----------|
| Latest release (newest entry in CHANGELOG.md) | Yes       |
| Older releases                                | No        |

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it responsibly:

1. Email **h3ossam@gmail.com** (or use the contact information published at
   [https://hossambalaha.github.io/](https://hossambalaha.github.io/)).
2. Do not open a public GitHub Issue for the vulnerability. Give the maintainer time to address it before any
   public disclosure.
3. Include a description of the issue, the affected file or phase script, reproduction steps where possible,
   and your assessment of the impact.

You can expect an acknowledgment of the report. Fixes are released through the normal release process and are
recorded in [CHANGELOG.md](CHANGELOG.md).

## Scope

This project is a research codebase: a set of standalone Python phase scripts that run locally on a machine
the user controls. It is not a deployed web service, does not expose any network interface, and does not
collect, transmit, or store user data remotely. Security considerations are therefore focused on the local
execution environment.

## The No-Secrets Contract

The pipeline requires **no secrets of any kind**. It calls no external APIs, authenticates with no service,
and uploads nothing: every phase script reads only the local paths configured in `config.pytorch.yaml` and
writes only to the local experiment folders. There are no API keys, tokens, or passwords to leak. The
`.env.example` template documents the standard environment variables the Python scientific stack itself
reads (`CUDA_VISIBLE_DEVICES`, `PYTHONHASHSEED`, `TORCH_HOME`, and the pip cache location); every entry is
optional, commented out, and none is a credential. If a fork or a future change introduces credentials, keep
them in a `.gitignore`d file or an environment variable, never in the committed configuration.

## Security Notes for Users

- **Datasets stay local.** All data (including sensitive or medical images and masks) is read from local
  directories configured in `config.pytorch.yaml`. Nothing is uploaded anywhere by the pipeline. If you
  process sensitive data, you remain responsible for the applicable privacy regulations (for example, HIPAA
  or GDPR) and for de-identifying your data.
- **Checkpoints are data.** Model files (`*.pth`, `*.pt`) can be crafted maliciously like any binary file.
  Load checkpoints only from your own runs or from sources you trust, and treat checkpoint files received
  from third parties with the same caution as any downloaded executable.
- **Dependencies.** The pipeline installs third-party libraries, including the author's HMB Helpers Package
  (see [ATTRIBUTION.md](ATTRIBUTION.md) for the full list). Use official sources (PyPI and the package
  repositories) and keep your environment updated so known CVEs in dependencies are patched.
- **Untrusted configuration.** Do not run the pipeline with a `config.pytorch.yaml` from an untrusted source
  without reviewing it first: it controls local paths, dataset handling, and the models that run on your
  machine.
- **Untrusted masks and datasets.** Images and label maps are data, but a hostile dataset can still waste
  resources or exploit image-decoder bugs. Prefer datasets from sources you trust.

## Support Scope

Security fixes cover the phase scripts, the configuration contract, and the repository tooling shipped in
this repository. They do not extend to the underlying deep-learning frameworks, the operating system, or the
HMB Helpers Package (which is maintained in its own repository with the same reporting channel).
