# DeepMUSHRA V2 team files

The caption review selects supervision for the training release. The metadata catalog preserves every production pair, virtual identity and targeted diagnostic, including pairs without a selected caption. It can be streamed one JSON object at a time.

| File | Contents |
| --- | --- |
| `train.caption.jsonl` | The 449,016 unique training pairs, each with its selected caption and two audio paths. Use for one pass over the unique examples. |
| `train.balanced.jsonl` | The frozen 470,160-exposure training order. Use for experiments with the agreed 10% identity distribution. Each changed pair appears once. Identity pairs repeat. |
| `train.balanced.ids.jsonl` | Pair ID for each exposure, in the exact order of the balanced caption file. |
| `valid.caption.jsonl` | 729 source-disjoint V2 development captions. These are the published V2 targets. The later training-only caption review did not change them. |
| `metadata.jsonl` | Master catalog with one row per distinct pair across the full source population. Includes production changes, identities, and separate diagnostic controls. |
| `train.metadata.jsonl`, `valid.metadata.jsonl` | Complete records for the respective caption split, in the same order as the unique caption file. Each row has the same fields and values as its master record. |
| `verification.json`, `alignment.json`, `SHA256SUMS` | Population counts, row and sampling checks, and file hashes. |

The three caption files and the balanced ID order keep the old paths operational through aliases. Training inputs remain reference audio followed by processed audio. Metadata is a sidecar. The original `release/train.metadata.jsonl` is the earlier compact selection sidecar. This directory's split metadata contains the complete records.

## Selecting examples

Use `caption_split == "train"` or `"valid"` to recover membership in the published caption datasets. A null value means no caption in these two exports. `source_split` records the historical partition even for excluded sources and diagnostics. Choosing only by `source_split` would incorrectly admit excluded items. `caption_row` is zero-based within the corresponding unique caption file. Join experiments by `pair_id`; a reference clip can have several processed pairs and a balanced training order can repeat a pair.

```sh
# Run in this directory on NNN. Extract chosen LP training fields.
jq -c 'select(.artifact=="LP") | {pair_id,processing_level,parameters,estimated_quality_mean,estimated_quality_category,perceived_severity,description}' train.metadata.jsonl

# Inspect one complete record, including the original DSP and caption provenance.
head -n 1 valid.metadata.jsonl | jq .
```

## Reading the fields

- `artifact` uses the production vocabulary, including `none` for an exact identity. `parameters` and `processing_level` describe the operator. For a production change, the sampling draw, original fixed condition or continuous target, seed and interval are available in `metadata.sampling`. Inspect `metadata.degradation` for algorithm details, parameters, regions and mask references. The original shard directory is in `production_record.source_dataset`.
- `estimated_quality_mean` and `estimated_quality_loss_proxy` are the stored provisional quality estimate on a 0–100 scale and loss on the same scale. An exact identity has 100 and 0 by construction in both splits. Diagnostics without a mapping have nulls. `estimated_quality_category` is the mapped category when available. `v2_pair.calibration` and `metadata.calibration_estimate` preserve the original mapping, support, uncertainty and assumptions for production rows.
- `estimated_severity` preserves the available synthetic target, including `none` on identity records. `perceived_severity` and `human_mushra_score` are unmeasured for these audio pairs. The catalog keeps the earlier compact training sidecar's identity convention under `curated_sidecar.perceived_severity`. Parameter levels, estimated quality categories and human judgments are distinct quantities.
- `v2_pair` is the complete published per-pair record from the V2 base, identity or targeted manifest. `metadata` is the complete original production metadata, including source, measurements, sampling, degradation, calibration and perceptual annotation. `production_record` retains its outer manifest fields. For identities and diagnostics the production metadata object is null and `reference_source` contains the corresponding recording metadata. A virtual identity has a zero-residual specification in `v2_pair.residual`.
- `description` is the exact assistant target in the specified caption split. For other pairs it is null. `teacher_record` contains the accepted V1 teacher annotation and its provenance. When its embedded production metadata is identical, that object appears once in `metadata`. `teacher_rejection` retains available rejection information. `v2_caption_sidecar`, `v2_caption_audit`, `v2_grounding_delta`, `curation_decision` and `curated_sidecar` preserve later review flags, original and replacement text, decisions and receipt references where available. A null review field can mean the pair was outside that review's scope.
- `source_eligibility` preserves source grouping and exclusions. `counterfactual_group_id`, `counterfactual_variant` and `energy_matches` link to matched comparisons. Full multi-pair ABX, ranking and other trial definitions remain in the parent V2 task manifests. Waveforms and masks remain at their recorded paths.

Validation contains 180 LP, 180 SH, 169 UN, 180 QN and 20 exact identities. All validation pairs come from two MAESTRO composition groups (390 and 339 pairs), with zero source-group overlap with the 917 training groups. This development split offers no speech coverage. The locked evaluation portal is separate. Automatic curation and transferred estimates do not establish perceived severity or caption correctness through listening.

## Provenance

The original curated training files are in `../release/`; the parent validation files are in `../../phase1_real_speech_music_v2/views/caption_sft/` and `caption_sidecars/` under the same views directory. All old file names remain usable. `epoch0` was the sampler's name for its first deterministic exposure order. `train.balanced.jsonl` points to that same file and can be used as a fixed training manifest.

The catalog assembly and verification scripts are in `../code/team_catalog.py` and `../code/team_catalog_verify.py`. They read the frozen releases by stable IDs and recorded byte offsets, validate pair identity at each join, and never render audio. The catalog contains per-pair evidence and links to external artifacts. For nested nulls, consult the relevant source record before interpreting a missing measurement.

