# Dataset release recipes

This directory archives dataset production and audit code in its server-side layout. The installed Python generator lives under `src/`. Select manifests for a training run from the [corrective release guide](../docs/corrective_dataset_releases.md) or the [full curated V2 guide](../docs/curated_v2_dataset.md).

| Recipe | Reproduction evidence |
|---|---|
| [V2 base and sampling views](production/phase1_real_speech_music_v2/README.md) | Scripts, sampling configs, release tests and population reports |
| [V2 caption curation](production/phase1_real_speech_music_v2_curated_half_v1/README.md) | Curation, sampling, publication and verification code |
| [Corrective captions](production/phase1_corrective_captions_v1/REPRODUCE.md) | Teacher, claim checks, cross-class caption review, scored export and loader receipts |
| [SH comparison pilot](production/phase1_sh_comparison_pilot_v1/README.md) | Matched reference pairs, exact mask construction, two-field training exports and scorer |
| [Caption overlap screen](experiments/captions/lp_sh_training_screen_20261207/REPORT.md) | Caption similarity and same-reference evidence |
| [SH and low-pass experiment](experiments/captions/sh_lp_factorial_20261208/REPORT.md) | Frozen protocol, matched acoustic measurements and separate [ODAQ release audit](audit_notes/odaq_sh_bandwidth_20261208/) |

The production scripts use the AudioLM server layout and depend on the accepted audio checkpoint, prior sidecars, source eligibility, environments and, for caption review, saved teacher assets. Some historical scripts contain absolute paths to the original run. Use the published files for training. For a new build, stage a separate remote run directory and check every input, output and cache path before invoking a writer. Reading the release or scoring predictions does not require rebuilding it.

To verify a downloaded or server-mounted release against Git, run from its **release directory** and point `sha256sum` at the corresponding file under this checkout:

```bash
sha256sum -c "$checkout/recipes/production/phase1_sh_comparison_pilot_v1/release/SHA256SUMS"
```

The small reports and figures here summarize measurements. Full manifests, WAVs, masks, weights, per-pair audit outputs and raw teacher logs remain on their research servers.
