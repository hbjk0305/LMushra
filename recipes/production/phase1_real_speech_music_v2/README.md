# DeepMUSHRA V2 on NNN

Start with [the distribution comparison](reports/V2_DISTRIBUTION_COMPARISON.md) and [dataset card](DATASET_CARD.md). The release is stored at `/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2`. It depends on the original WAV paths, accepted checkpoint, and caption release remaining available on NNN.

| Experiment | Entry point |
|---|---|
| Caption-only SFT | `views/caption_sft/train.jsonl` and `valid.jsonl`. Two ordered audios and messages. Final provenance is separate in `views/caption_sidecars/`. |
| Matched LoRA pilots | `views/pilots/{original_distribution,identity_05,identity_10,identity_20}/structured.jsonl`. Each contains 4,000 exposures. Use sibling `caption.jsonl` for prose. The `_original_artifacts` variants preserve relative artifact proportions. |
| Acoustic family prediction or digital change | `views/artifact_classification/` or `views/change_detection/`. Resolve IDs through `views/pairs/` or `scripts/pair_inputs.py`. |
| Energy-controlled ABX | `views/abx/{train,valid}.jsonl` and separate answer keys. Report T1, T2, T4 and T6 separately. Gain-only and additional matched QN are in `views/abx_extended/`. |
| Relative-quality and caption ranking | `views/relative_quality/` for proxy targets; `views/contrastive_caption/train.jsonl` for factual caption comparisons. |
| Evaluation cases | Use the five dedicated, separately keyed panels in `views/evaluation/` for eligible changed examples, matched identity/change, energy matches, gain-only challenges and alternative LP. For the underlying evidence, filter `manifests/energy_matches.jsonl` for existing strict matches and `views/extended_controls/valid.jsonl` for gain, FIR or matched QN. |

## Reproduction

Run on NNN with the installed project and pinned loader environments. A fresh build requires room for roughly 11 GB of derived data and continued access to the frozen source population. It uses CPUs. Absolute paths for new files change with the destination; stable IDs and WAV contents are deterministic. Use the published SHA manifest for in-place integrity verification.

```bash
cd /scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2
sha256sum --quiet --check SHA256SUMS
bash scripts/reproduce.sh /scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2_replay
```

For a different exposure budget use a fresh output name. This creates ID manifests, which can be resolved lazily. For all-reference ABX mining use a fresh destination.

```bash
source /scratch/tingyup2/projects/AudioLM/env.sh
python scripts/sample.py --exposures 100000 --output pilots_100k
python scripts/abx.py --all-references --scale 1 --destination /scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2/views/abx_all_ref_replay
```

`audit/index.sqlite` provides indexed lookup for IDs, source groups, eligibility, original metadata byte offsets and final caption decisions. `manifests/base_audio_index.jsonl` contains the full portable records. `manifests/virtual_identities.jsonl`, `counterfactual_groups.jsonl`, `counterfactual_extensions.jsonl` and `targeted_audio.jsonl` describe additions. Read caption audit and grounding-delta records by ID. Absolute locators are consumed by the audio loader only.

Validation uses 166 existing V1 tests and 22 V2 tests, plus the archived ms-swift loader/DAC collator on 42 fixture rows. The structural and target checks cover the full standard SFT export. The actual loader uses a bounded sample and fixture text token IDs. No model forward or training was run. [Audit](reports/V2_AUDIT.md) · [Design](reports/V2_DESIGN.md) · [ABX evidence](reports/V2_ABX_DATASET_AUDIT.md) · [Caption audit](reports/V2_CAPTION_QUALITY_AUDIT.md) · [Rendering costs](reports/V2_INCREMENTAL_GENERATION_REPORT.md)
