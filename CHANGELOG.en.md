# Changelog

## Unreleased

- Reuse complete legacy `models/<name>` snapshots for default HF revisions when the canonical directory is missing or incomplete. Keep downloads in the canonical destination and isolate non-main revisions and custom paths.

- Add Chinese/English console and guide text, request-scoped language, localized training progress and Hub reports, and an English chapter manifest.
- Follow Hub language even before environment settings are saved; keep action labels on one line.


- Stream unbuffered training logs with loading-stage heartbeats, actual optimization progress and ETA; refresh progress lines in place and preserve polling offsets across log rollover.

- Automatically adapt TOFU QA formatting to tokenizer chat templates, share masking/generation rules across training and evaluation, and preserve checkpoint fallback formats.

- Simplify MUSE UI to fixed Hugging Face News/Books sources and dropdown splits (forget, retain1/retain2), ignoring stale local-source form settings.

- Add MUSE News/Books training to the console and Hub with HF/local sources, configurable splits and enforced method compatibility.

- Align environment/common settings with alignment, support GPU selection and true device_map=auto loading, and preserve cross-device gradients.
- Unify retain-loss strength across all methods with retain_weight; keep legacy RMU alpha compatibility.

- Expose RMU alpha as the retain representation-MSE weight, defaulting to 1, and remove its redundant parameter subheading.

- Move the LoRA toggle and parameters into common training settings; support full updates when disabled and lock LoRA off for RMU.

- Default console and Hub training outputs to `<model>/unlearn/<method>`, saving model files directly there; preserve custom paths and existing output directories.

- Separate forgetting methods from retain loss: CE by default, optional KL with an initial-model reference, and fixed representation MSE for RMU.

- Remove duplicate Hub training controls and export read-only YAML directly from the current chapter form.

- Expose GA, NPO, SimNPO, ME, DPO, IDK and RMU in the training console and Hub, with method-specific controls, preflight checks and reports.

- Renumber machine unlearning to 5-1 and accept legacy 4-1 Hub configurations.
- Align the training console layout with alignment; show training controls, logs and output paths.
- Share configuration generation between the console and Hub, including scheduler, warmup, LoRA and output settings.
- Default the workbench to training only and auto device/precision; resolve auto placement against worker-visible GPU free memory.

## [0.1.2] - 2026-12-14

- 测试一键更新

## [0.1.1] - 2026-12-14

- Report environment creation, package installation and validation to the Hub progress panel.

## 0.1.0

- Added the TrustLLM Hub chapter for TOFU/NPO training and evaluation.
- Added the integrated online trainer, guide, environment setup, and structured Hub results.
