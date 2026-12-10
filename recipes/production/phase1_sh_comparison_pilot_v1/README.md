# DeepMUSHRA SH comparison pilot v1

The **combined** view teaches selective loss among retained detail on original and bandwidth-limited references. The target describes the difference between the supplied reference and processed audio. Both inputs share the low-pass filter in a filtered-reference SH example. All views use 44.1 kHz mono, reference first.

```bash
root=/scratch/tingyup2/projects/AudioLM/production/phase1_sh_comparison_pilot_v1
train="$root/release/train.combined.jsonl"
valid="$root/release/valid.jsonl"
blind="$root/release/valid.inputs.jsonl"
```

| File under `release/` | Description |
|---|---|
| `train.combined.jsonl` | Recommended 2,000-row classification-and-caption view. 200 identity, 450 each LP, SH, UN, QN. Includes full-band and shared-LP SH with both 1 and 4 kHz starts. |
| `train.baseline.jsonl` | Matched control. New SH always starts at 4 kHz on an original reference. |
| `train.lower_start.jsonl` | Varies the SH start on original references. |
| `train.lp_background.jsonl` | Varies reference bandwidth while new SH starts at 4 kHz. |
| `valid.jsonl` | 514 labeled training-time validation rows, 72 original reference clips, 33 source groups. All four training views use the same split. |
| `valid.inputs.jsonl` | The same 514 pairs with the assistant answers removed. Use for held-out inference. |
| `*.metadata.jsonl` | Row-aligned sidecars with stable pair ID, original reference ID, source group, audio paths, operator provenance, and evidence; new SH rows also point to the exact mask. Join by ID or verified ordered path pair. |
| `valid.lp_sh_controls.jsonl` | 22 same-excerpt LP-versus-SH comparisons, including two within 3 dB of spectral distortion magnitude. |
| `valid.lp_sh_energy_controls.jsonl` | 15 within-corpus comparisons across different clips, matched within 1 dB without reusing a pair in this panel. |
| `diagnostic.mixed.inputs.jsonl` and `diagnostic.mixed.metadata.jsonl` | 246 clean-reference versus LP+SH pairs for open-ended description. Sidecar records both operators and whether each LP control passed. Perceptual dominance is unknown. |

### Supervision

The top-level fields are `messages` and `audios`. The assistant returns a JSON object with **degradation_type** and **description**. Use the ordinary DAC/ms-swift training loader and a two-field output parser. The numeric-score rubric/evaluator requires a different contract. New SH configurations have no validated quality mapping. Exact identities retain the metadata convention of 100, and existing proxy estimates stay in the sidecars. Neither scores, parameters, source IDs nor masks are in the model prompt. Residuals are available by subtracting the exact decoded pair. No residual is a model input.

One actual training pair, `eb8f6197cc4131d5df447770`, has a 16 kHz-filtered MAESTRO reference. Relative to that reference, the processed clip has SH from 1 kHz. Selected active regions lost 11.40 dB, adjacent active regions lost 0.18 dB, and 22 frequency bands had reference activity and a measured change in both mask states. Both clips have the same bandwidth filter. Its target is:

```json
{"degradation_type":"SH","description":"Parts of the sound briefly thin out. Nearby details remain in place as those parts come back."}
```

### What differs between arms

Each training view contains exactly the same ordered target text, artifact labels, original reference clips and groups. They are **alternative experiments**. Concatenating the four would repeat the common examples. In each arm 1,678 supervised pairs come from the verified 2,000-row corrective main set. The other 322 include 156 SH, 40 LP-only, and 126 deliberate identity comparisons. Each unchanged waveform is reused as both inputs. The main set's UN and QN examples are all replayed. The extrapolated supplement is outside this pilot.

| New SH in the combined view | Original reference | Shared 15 or 16 kHz LP reference |
|---|---:|---:|
| 1 kHz start | 39 | 38 |
| 4 kHz start | 39 | 40 |

An additional 294 existing pure SH rows supply the remaining SH exposure. Both cutoffs occur in SH, LP-only, and identity comparisons across the pilot. All four training arms contain identical LP-only and identity controls. The baseline is a matched audio comparison, rather than the previously published three-field rubric run. The existing verification study and benchmark observation motivated this design; no ODAQ recordings, scores or comments entered these manifests.

### Acoustic and caption checks

- Selected six training clips and three validation clips per corpus for new renders (42 and 21). The eligibility pool comes from the source-group-disjoint mixed split. Selection considers source groups and reference energy. This deliberately emphasizes signal-bearing examples; it is not a population estimate of audibility. Including replay, every training view spans 849 reference clips and 347 source groups. Zero group, parent-recording SHA or reference-ID overlaps with the complete parent mixed validation split. Older checkpoints may have seen recordings under earlier splits.
- Applied the original causal Butterworth LP as a shared background or as an isolated change. For SH, selected independent 500 Hz by four-frame regions on a Hann 2,048/512 STFT at probabilities 0.10, 0.30 and 0.70, with matched random masks above 4 kHz between start conditions. Metadata seeds reproduce this mask scheme using the 1 kHz origin and clearing bins below 4 kHz for the higher-start condition. The reference for the SH step is the decoded saved LP waveform when applicable.
- Required reference-active selected and adjacent regions below 14 kHz, each containing at least 24 cells and more than 0.001% of reference spectral energy. Selected cells must lose more than 4 dB, nearby retained cells lose less than 4 dB, and the contrast must exceed 5 dB. For 1 kHz examples the 1–4 kHz band must independently pass. At least two bands must show sufficient active frames in both mask states and at least 5 dB between-state contrast. These are signal checks. Listener recognition remains unmeasured.
- LP captions require reference-active stopband energy above 0.002% of total, over 8 dB of stopband loss and under 0.45 dB of lower-band change. Across the two splits, 64 of 126 new LP-only pairs failed. Their filtered waveforms can still serve as a common reference when the differential SH evidence passes. Across splits 27 SH renders failed. A training slot drops from all four arms if any member fails, leaving 156 of 168 complete slots.
- The 1,678 parent descriptions and their original curation provenance are preserved. The new supervision uses a small authored bank of listening-style descriptions gated by the measurements. For matched SH slots the exact same wording is used across all four arms so that text cannot explain an arm difference. The bank limits linguistic variety. New words carry no claim of an actual listener observation. Across train and development there were zero normalized cross-class exact duplicates. Offline semantic and word/character similarity screens supplement the signal checks; the maximum sentence cosine involving a new description and a different class was 0.772. Automated screening cannot certify that all readers distinguish every paraphrase.
- Independent checks covered saved audio length, rate, finite samples and clipping, identities, reference order, exact replay of sampled masks and processed WAVs, source separation, and metadata/target alignment. Strict ms-swift loading, decoding and DAC collation passed 54 fixtures. The first loader attempt hit the Linux Unix-socket path-length limit. The successful run used a shorter remote temporary directory.
- 882 unique float32 WAVs (1,555,918,560 bytes) across all arms and diagnostics. 844 are referenced by at least one single-label train or validation row. All rendered masks and exclusion reasons remain available for audit. The four training manifests share their underlying files.

### Experiment and scoring

First compare **baseline** vs **combined** from the same V2 checkpoint, with the same training recipe, seed, step budget and prompt. For an attribution study, compare the two factor-specific views. The fixed identity exposure is 10% throughout. Freeze validation before training. For checkpoints produced before the mixed split, check their source exposure before interpreting generalization.

Generate predictions from `valid.inputs.jsonl` using only the ordered pair and the common prompt. Store one JSONL record per response with `pair_id` **or** both ordered `audios` plus `response`. Response may be an object or a JSON string. If both keys are present they must agree. Do not append predicted descriptions to the prompt.

```bash
cd "$root"
bash run.sh score combined.predictions.jsonl --baseline baseline.predictions.jsonl > comparison.json
```

Report SH recall, SH→LP confusion, false SH on LP-only and identity controls, the invalid-output rate, and within-corpus matched results. The scorer provides paired source-group bootstrap intervals for changes and breakdowns by reference bandwidth, start, probability, and corpus. Validation has 369 SH, 40 LP, 63 identity and 21 each UN/QN; raw overall accuracy overweights SH. Only 22 LP positives specifically address the high-cutoff case. For captions, hide predicted class names and have an independent reader classify the acoustic statement as selective loss, broad roll-off, noise replacement, added noise, identity or unclear. Pass those reads with `--caption-reads reads.jsonl` (`pair_id`, `signature`, with the valid spellings in `code/score.py`). Report ambiguous prose separately even when the emitted class label is correct.

Pre-specified directional test: combined should improve SH recall and reduce SH→LP errors, including on filtered references. As a provisional guardrail, flag an increase greater than five percentage points in false SH on LP or identity. Report counts and confidence intervals, especially for high-cutoff LP and small matched panels. Neither the size of the signal change nor an improvement on this synthetic validation set establishes listener accuracy or ODAQ generalization. Model training and checkpoint predictions are separate from this dataset release.

### Reproduction

Run the stages from this directory on NNN with `bash run.sh STAGE`. In order: `choose`, `render --smoke`, `render`, `export`, `match_controls`, `check`, `semantic`, `loader`, `selftest`. Use a separate versioned sibling directory for regeneration. The scripts resolve project paths from that location; manifests contain its absolute paths. Existing V2 and corrective sources are read-only inputs. `reports/` contains validation receipts, new-audio hashes, exclusion reasons and caption similarity measurements. Verify the distributable files with `sha256sum -c SHA256SUMS`.
