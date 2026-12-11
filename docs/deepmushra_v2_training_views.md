# DeepMUSHRA V2 training views

For new runs, pair the curated V2 balanced training file with the seven-corpus development file from the same directory. The 4,000-row and full-population views below are earlier releases. [Current manifests, file examples and source reservations](curated_v2_dataset.md)

## Earlier fixed-10 views

**The original fixed-10 pilot used `identity_10`.** The team chose 10% exact identity and 22.5% each of bandwidth limitation (LP), spectral holes (SH), unmasked noise (UN) and signal-shaped additive noise (QN). This is an experimental setting. Its optimality and the prevalence of identities in deployment are unknown. The earlier 0%, 5%, 20% and original-artifact-proportion manifests remain historical controls. Further ratio ablations are deferred.

On NNN the ready-to-use prose SFT manifest is

```text
/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2/views/pilots/identity_10/caption.jsonl
```

Use the sibling `structured.jsonl` for the three-field assistant target, or `train.ids.jsonl` for sampling from the shared audio pool. The frozen pilot contains 4,000 distinct pairs across 916 training groups, with 400 virtual identities and 900 examples of each artifact. The full V2 training SFT file contains 25,872 identities in 898,047 rows (2.88%). Selecting that file directly gives a different exposure ratio. For a larger run, apply the same quotas to **training-eligible IDs**; for example, 100,000 exposures require 10,000 identities and 22,500 of each artifact. Multiples of 40 permit exact integer quotas. The published sampler exhausts each class before replacement and cycles source groups and available strata. Exposures can reuse existing pairs. Keep validation on its original partition and report results by class.

### Caption comparison on the fixed-10 pilot

The improved caption layer uses the same 4,000 training exposures. On NNN use `/scratch/tingyup2/projects/AudioLM/annotations/fixed10-caption-repair-v1/release/train.jsonl` for prose, or the sibling `train.structured.jsonl` for structured output. Use the original `identity_10` files above as matched controls. [Caption policy, artifact-specific results and paired examples](fixed10_caption_repair_pilot.md)

For the improved prose target, use the 4,000-row pilot with the 729-row source-disjoint V2 validation file. [Training quick start and DAC launch commands](train_fixed10_v2.md)

## V1 and V2 populations

| Property | V1 | V2 |
|---|---|---|
| Audio | 1,000,000 accepted physical triplets, 250,000 per artifact | Index retains all 1M. Source filtering admits 872,175 changed training pairs and 709 changed validation pairs. |
| References | 29,514 distinct saved reference clips from 13,008 parent recordings in 1,097 groups | 25,872 eligible train clips in 917 groups and 20 validation clips in two groups |
| Exact identities | Zero in the accepted production checkpoint | One logical pair per eligible reference clip, same WAV in both slots and a virtual zero residual |
| Caption targets | 999,773 accepted LLM descriptions, 964,747 train and 35,026 validation; 227 rejected | Conservative full SFT has 898,047 train and 729 validation rows including identities. The fallback audit distinguishes original wording, templates for flagged captions and technical-only targets for missing teacher captions. |
| Additional audio | Original 44.1 kHz mono, aligned 10-second recordings | 124 diagnostic pairs, comprising 92 gain controls, 24 alternative LPs and eight energy-matched QNs; 248 new WAVs |
| Perceptual supervision | Transferred quality proxy and teacher descriptions | Digital identity and operator are known. Proxy rankings and unverified descriptions have separate targets. |

Both SFT variants supply exactly two ordered audio files, reference then processed. Residual, operator, filename text, thresholds, source metadata and quality proxies stay outside model prompts. Structured targets use `"none"` severity for exact digital identity and JSON `null` for unverified changed-pair perceptual severity. Legacy severity losses need to handle that null.

## Where to find the data on NNN

```bash
project=/scratch/tingyup2/projects/AudioLM
v1="$project/production/phase1_real_speech_music_v1"
v2="$project/production/phase1_real_speech_music_v2"
captions="$project/annotations/caption-poc-fast-v3/run/snapshots/population_1000000/calibrated_llm"
```

| Resource and path | Intended use |
|---|---|
| `$v1/manifests/checkpoint_1000000/{train,valid}.jsonl` and `{train,valid}.metadata.jsonl` | Authoritative accepted V1 audio and technical supervision; 964,965 train and 35,035 validation |
| `$captions/{train,val}.jsonl` and matching `.metadata.jsonl` | Original V1 calibrated LLM text, source evidence and teacher provenance |
| `$v2/manifests/base_audio_index.jsonl`, `source_eligibility.jsonl`, `virtual_identities.jsonl` | Stable pair IDs, existing paths, group/split eligibility and logical identities |
| `$v2/views/pilots/identity_10/{caption.jsonl,structured.jsonl,train.ids.jsonl}` | Chosen 10% exposure for prose, structured LoRA and ID-based sampling |
| `$v2/views/caption_sft/{train,valid}.jsonl` and `views/caption_sidecars/` | Full conservative V2 text pool and selected-target provenance |
| `$v2/views/artifact_classification/`, `views/change_detection/`, `views/pairs/` | Direct acoustic family and digital-change targets; resolve pair IDs to ordered waveforms |
| `$v2/manifests/counterfactual_groups.jsonl`, `counterfactual_extensions.jsonl`, `energy_matches.jsonl`, `targeted_audio.jsonl` | Compare interventions on one reference, including strict energy matches and additional diagnostic operators |
| `$v2/views/abx/` and `views/abx_extended/` | 12,000 train and 240 validation main trials; 160 train and 40 validation additional exact-energy controls; separate trial inputs and answer keys |
| `$v2/views/relative_quality/` and `views/contrastive_caption/train.jsonl` | 985 train and 38 validation proxy ranking pairs; 795 factual caption comparisons for training |
| `$v2/views/evaluation/{eligible_changed,identity_changed,energy_matched,gain_only_hard_negatives,alternative_operator}/` | Validation panels with 709, 40, 24, 12 and 8 cases respectively; each has a separate key |
| `$v2/views/caption_review_pilot/train.jsonl` | 256 training examples with source wording, template and evidence, 64 per family |
| `$v2/manifests/caption_audit_{train,valid}.jsonl` and `caption_grounding_delta_{train,valid}.jsonl` | First-pass decisions and second-pass changes, joined by pair ID. Final decisions also live in `$v2/audit/index.sqlite`. |

All historical V1 validation groups had prior diagnostic exposure. The restricted V2 validation panel uses two previously unused MAESTRO parent recordings and has no speech. Its groups are disjoint from V2 training. Treat it as a small diagnostic panel. ODAQ and locked DAPS remain external. [V1 caption datasets and calibration resources](dataset_handoff_guide.md) · [V2 fallback investigation](v2_caption_fallback_audit.md)

