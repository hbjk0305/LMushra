# Corrective captions and spectral-hole comparisons

Use **SH comparison** to test whether a model distinguishes spectral holes from bandwidth loss. Use **corrective captions** for the earlier scored rubric experiment. The NNN paths below point to published manifests. Git contains the recipes, verification summaries and release checksums.

```bash
production=/scratch/tingyup2/projects/AudioLM/production
pilot="$production/phase1_sh_comparison_pilot_v1/release"
train="$pilot/train.combined.jsonl"
baseline="$pilot/train.baseline.jsonl"
valid="$pilot/valid.jsonl"
blind="$pilot/valid.inputs.jsonl"

corrective="$production/phase1_corrective_captions_v1/release"
scored_train="$corrective/main.rubric.jsonl"
score_supplement="$corrective/supplement.rubric.jsonl"
```

| Manifest | Rows | Description |
|---|---:|---|
| `$train` | 2,000 | 200 exact identities and 450 each of LP, SH, UN and QN. Includes 77 SH comparisons starting at 1 kHz and 78 on a common low-pass background. The sets overlap. |
| `$baseline` | 2,000 | Same ordered texts, class counts, original clips and source groups. New SH starts at 4 kHz on original references. Train it as a separate comparison arm. |
| `$valid` / `$blind` | 514 each | Same validation pairs across 33 source groups disjoint from training. The blind view contains user prompts and audio only. |
| `$scored_train` | 2,000 | Earlier curated release. Same 10% identity and 22.5% per changed family. Its three-field assistant target includes an integer quality proxy. |
| `$score_supplement` | 100 | Twenty Bad proxy targets per changed family plus twenty Excellent SH. These are explicitly extrapolated estimates. |

Both datasets use top-level `messages` and `audios`, with reference first. **Pass prepared SH rows directly to the training loader.** The SH assistant target contains `degradation_type` and `description`; a rubric conversion that requires a numeric score changes this task. New SH conditions have no validated quality mapping. The source group, operator parameters, acoustic evidence and target provenance are in the corresponding `*.metadata.jsonl` sidecars. Join by stable `pair_id` or the verified ordered audio paths.

For example, SH pair `eb8f6197cc4131d5df447770` uses a common 16 kHz low-pass on both recordings. SH starting at 1 kHz is the only additional processing on the second input. Selected regions lost 11.40 dB, while neighboring retained regions lost 0.18 dB. Its exported target reads:

```json
{"degradation_type":"SH","description":"Parts of the sound briefly thin out. Nearby details remain in place as those parts come back."}
```

The SH pilot passed 54 DAC loader fixtures and 40 bit-exact regeneration checks. The earlier scored release passed 40 loader fixtures. These checks establish the audio and training contracts. Model recognition and listener accuracy require separate evaluation.

- [SH training views, single-label and mixed diagnostics, and scoring commands](../recipes/production/phase1_sh_comparison_pilot_v1/README.md)
- [Scored corrective release and caption review results](../recipes/production/phase1_corrective_captions_v1/README.md)
- [LP/SH caption ambiguity in V2](../recipes/experiments/captions/lp_sh_training_screen_20261207/REPORT.md)
- [SH frequency-range and bandwidth experiment](../recipes/experiments/captions/sh_lp_factorial_20261208/REPORT.md)
- [Original full V2 file guide](curated_v2_dataset.md)
