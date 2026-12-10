# Fixed-10 caption repair pilot

Use this 4,000-pair NNN training view to compare natural-language caption supervision with the frozen V2 targets. Both views have the same ordered pair IDs, prompts, audio paths, source groups and per-row exposure. There are 400 exact identities and 900 each of LP, SH, UN and QN. The team chose this 10% identity share for experiments. Each ID appears once.

```text
/scratch/tingyup2/projects/AudioLM/annotations/fixed10-caption-repair-v1/release/
```

| File | Use |
|---|---|
| `train.jsonl` | Caption SFT with a prose assistant response |
| `train.structured.jsonl` | Same pairs with artifact, estimated severity and description targets |
| `train.metadata.jsonl` | Sidecar keyed by pair ID. Contains V1 wording and provenance, V2 targets and flags, technical template, final description, selected action and reason, measured signal evidence and teacher receipts |
| `train.ids.jsonl` | Byte-identical copy of the parent view’s ordered IDs |
| `quality.json`, `examples.json`, `validation.json` | Counts, selected before-and-after records and loader/source checks |
| `prompt_policy.json`, `teacher_provenance.json`, `receipt_inventory.json`, `SHA256SUMS` | Exact prompts, model revision and hashes, active request/response batches, release integrity |

Both student exports have only `messages` and `audios` as top-level fields. They pass exactly two ordered files, reference first and processed second. Keep the metadata sidecar outside the prompt. Structured severity is `null` for changed pairs and `"none"` for exact identity. Identities use the same WAV twice. The original caption has no V1 entry for those rows.

## How the caption was chosen

1. The editor compared the V1 wording with the applied operator, measured energy changes in three bands, artifact-specific measurements, time–frequency support and RMS change. Retention also required an evidence-aware reviewer, a separate caption-only claim extractor and form checks.
The editor sometimes disputed wording that the two semantic checks accepted. A further clause-by-clause audit examined 33 such originals that passed conservative scope and band checks. It cleared 0 for verbatim retention. A separate whole-sentence check certified 5 originals using measured upper-band loss, lower-band or whole-signal energy stability, or SH selectivity. It required complete coverage of the sentence, a passing evidence review, a passing caption-only claim check, and successful negative tests for direction, scope and appended listener claims. The sidecar preserves the dissenting verdict. Uncovered clauses could still proceed through minimal editing.

2. The editor first tried to preserve an acoustic clause from the original. Bounded clause edits removed unsupported degree, timing, quality or source claims. A local edit required two adjacent informative source words and at least 65% in-order source-word coverage among the proposed informative words. The reviewers then checked the actual edited sentence.
3. For pairs without an accepted edit, frozen Qwen3-32B received qualitative facts derived from the measurements. It could make two attempts in the initial hierarchy. A failed final prose check could trigger one additional constrained attempt. Each candidate faced the same scope, direction, specificity and style checks. Unsupported wording could be trimmed before review. The writer received neither ODAQ quality estimates nor source names, audio or listener reports.
4. Remaining cases received a deterministic acoustic sentence grounded in the operation and measured evidence. A rejected fallback could be shortened and reviewed again. The original V2 technical sentence remains in the sidecar. Identities retained their canonical factual sentence after verification of exact waveform equality.

A final proofreading pass examined each distinct target without showing its operator. Grammar and scope rules also screened for dangling words from clause deletion, listener claims and extent claims. This reopened 925 changed targets. For these pairs, the pipeline tried supported original clauses first, then cleaned or freshly constrained teacher text and finally a verified acoustic fallback. All approved variants were rechecked for acoustic direction and factual scope. The canonical identity sentence was checked directly against waveform equality; the text-only proofreader had incorrectly treated it as vague.

The evidence reviewer saw the caption and measurements. A separate invocation saw only the caption and extracted primary and secondary acoustic claims plus a risk label. Code compared those claims with the operator and measurement direction. For example, upper-tone contrast loss under UN required measured contrast to fall by more than 0.05 dB. QN allowed added noise or local noise shaping. These thresholds are caption checks. They do not measure listener sensitivity.

## Measured pilot results

| Class | Rows | Retained | Minimal edit | Regenerated | Acoustic fallback | Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| Exact identity | 400 | 400 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| LP | 900 | 3 (0.3%) | 732 (81.3%) | 125 (13.9%) | 40 (4.4%) | 0 (0.0%) |
| SH | 900 | 2 (0.2%) | 702 (78.0%) | 181 (20.1%) | 15 (1.7%) | 0 (0.0%) |
| UN | 900 | 0 (0.0%) | 251 (27.9%) | 520 (57.8%) | 129 (14.3%) | 0 (0.0%) |
| QN | 900 | 0 (0.0%) | 374 (41.6%) | 525 (58.3%) | 1 (0.1%) | 0 (0.0%) |
| **All** | **4,000** | 405 | 2059 | 1351 | 185 | 0 |

Among 3,600 changed pairs, 1,897 original V2 targets exactly matched the row’s technical template. The new layer had 0 exact technical matches and 185 deterministic acoustic fallbacks. These are separate counts. Retention includes the 400 virtual identity responses. Percentages use the row’s class denominator.

| Changed class | V1 passing first-pass wording and evidence checks | V2 passing those first-pass checks | Pairs sent to writer | Pairs with ≥2 writer attempts |
|---|---:|---:|---:|---:|
| LP | 50 | 41 | 170 | 57 |
| SH | 9 | 8 | 197 | 11 |
| UN | 0 | 0 | 649 | 251 |
| QN | 1 | 0 | 526 | 1 |

Each changed class has 900 rows. These baseline passes use the initial form checks, evidence reviewer and caption-only claim extractor on historical targets. The additional final proofreading pass covered the selected new targets. Final captions were selected through this policy, so passing it is an acceptance criterion. It does not measure independent perceptual accuracy.

| Class | V2 exact technical | New exact technical | Distinct V2 sentences | Distinct new sentences | Most frequent new sentence |
|---|---:|---:|---:|---:|---:|
| none | 0 | 0 | 1 | 1 | 400 |
| LP | 403 | 0 | 661 | 455 | 108 |
| SH | 486 | 0 | 564 | 516 | 51 |
| UN | 292 | 0 | 693 | 244 | 127 |
| QN | 716 | 0 | 473 | 315 | 111 |

The number of distinct sentences fell in every artifact class. Sentence diversity counts use exact strings. A repeated sentence can be appropriate for a shared mechanism, but repeated wording and similar regeneration styles limit linguistic coverage. Several SH captions describe upper-band energy loss, a property they can share with LP. Accurate supervision of an effect does not imply its caption uniquely identifies that effect.

## When operator and clip measurements differ

Sixty LP pairs had a measured increase above 0.05 dB in the 10–22.05 kHz band. All 60 increases were independently reproduced from the saved WAVs with the original STFT. In 53 of them the measured stopband energy also failed to decrease by 0.05 dB. Their median reference energy fraction above 10 kHz was 0.0000803%. When the first and last 100 ms were excluded, upper-band energy decreased in all 53, by a median of 7.08 dB. The whole-excerpt statistic is sensitive to the excerpt boundaries. It does not establish that the filter boosts treble or that the clip sounds brighter. For these 53 pairs the reviewers required the measured direction when describing whole-excerpt upper-band energy. The sidecar stores both measurements. UN had 123 pairs without a post-processing mean reference-peak contrast measurement. A caption about tonal replacement could use operator evidence there; a specific claim of lower measured peak contrast required both values.

## Matched examples

### LP · `8f7bea42aff7b16bce869bbb`

- **V1** The processed audio exhibits a noticeable reduction in high-frequency content compared to the reference, with a more subtle change in the mid-frequency range.
- **V2** Low-pass filtering has a passband edge of 10.50 kHz.
- **New** Compared with the reference, the processed audio shows a reduction in high-frequency content.
- **Decision** minimally edited. Measured 10–22.05 kHz energy change -6.183 dB. Stopband energy change -7.27 dB.

### SH · `03b9868a0f53b322192e561b`

- **V1** The processed audio shows a slight reduction in high-frequency energy compared to the reference, with some spectral regions affected more than others. The overall quality appears to be moderately lower, though the impact may vary depending on listening conditions.
- **V2** Random spectral bands above 4 kHz are zeroed with per-band/block probability 46.8%.
- **New** The processed audio shows a reduction in high-frequency energy compared to the reference, with some spectral regions affected more than others.
- **Decision** minimally edited. Selected 38.096% of time–frequency cells. Selected-cell energy change after reconstruction -7.69 dB.

### UN · `bd6420348e557119af06f017`

- **V1** The processed audio exhibits a subtle but noticeable shift in tonal balance and clarity compared to the reference, with a reduction in the prominence of tonal peaks and a slight increase in spectral noise, resulting in a less defined auditory character.
- **V2** Peak-selected bands above 3.00 kHz are replaced with envelope-shaped noise.
- **New** Selected upper tonal detail is replaced by noise-like texture, reducing the contrast of reference tonal peaks.
- **Decision** regenerated. Mean contrast of selected reference tonal peaks, reference 12.92 dB and processed 1.13 dB.

### QN · `d42d80b8be22c922ceafa378`

- **V1** The processed audio shows a noticeable reduction in clarity and an increase in background noise compared to the reference, particularly affecting higher frequencies.
- **V2** Local spectral-shaped noise is added at a target waveform SNR of 2.71 dB.
- **New** A layer of noise, shaped to match the surrounding spectral content, is present in the processed audio.
- **Decision** regenerated. Measured waveform SNR 2.71 dB. Cosine similarity between the smoothed noise and reference power spectra 0.992.

### Exact identity · `49bf253f58b2f2d8901504ee0c8b0d88`

- **V1** No V1 caption exists for this virtual identity.
- **V2** The processed audio is identical to the reference.
- **New** The processed audio is identical to the reference.
- **Decision** retained. Exact same waveform file in both input positions; sample-for-sample equality and zero residual.

### A changed pair retained verbatim · SH · `d472b88b2a98d1e49936bf73`

- **V1** The processed audio shows a reduction in higher frequency content compared to the reference, with some spectral regions being more affected than others.
- **V2** The processed audio shows a reduction in higher frequency content compared to the reference, with some spectral regions being more affected than others.
- **New** The processed audio shows a reduction in higher frequency content compared to the reference, with some spectral regions being more affected than others.
- **Evidence** Selected 40.509% of time–frequency cells. Selected-cell energy change after reconstruction -14.21 dB.

### A deterministic acoustic fallback · UN · `411c5d8e351510b960ca6a0f`

- **V1** The processed audio has a subtle but noticeable shift in tonal contrast and spectral balance compared to the reference, with a modest overall quality impact suggested by the available estimate.
- **V2** Peak-selected bands above 5.00 kHz are replaced with envelope-shaped noise.
- **New** Some upper tones have less contrast against the nearby frequencies in the processed recording.
- **Evidence** Mean contrast of selected reference tonal peaks, reference 13.61 dB and processed 0.25 dB.

## Validation and limits

The existing ms-swift loader read all 4,000 rows from each export. The DAC plugin collated all 4,000 ordered pairs. 7,482 distinct WAV paths had 441,000 mono samples at 44.1 kHz. Decoded equality held for all 400 identities; all 3,600 changed pairs differed. There are 2,880 reference clips across 916 training groups, with zero group overlap against the two eligible V2 validation groups. All eight original V1 audio/caption manifest digests and 368 entries in the V2 checksum inventory passed.

The active inference receipts include 16 incomplete or unparseable responses. Each failed its gate. All accepted changed targets have complete reviewer and claim-extractor responses; their IDs and evidence are in the metadata sidecar.

The initial evidence reviewer alone classified 10 of 16 constructed controls correctly. Adding the caption-only claim check brought that to 16 of 16 on the same development controls. A further 24 bounded checks covered scope, audibility, content, style and clause edits. Four semantic cases exercised LP direction reversals and missing UN contrast measurements. These challenge cases informed the rules and do not estimate accuracy on unseen captions. The editor, writer and reviewers share model weights and can share errors. Mild acoustic modifiers and extent language receive conservative treatment. Operator evidence can justify a processing statement even when the difference is very small. Audibility, human severity and downstream captioner performance remain unmeasured.

For a matched comparison use `/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2/views/pilots/identity_10/caption.jsonl` as the frozen prose control, or `/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2/views/pilots/identity_10/structured.jsonl` as the structured control. Keep the same view and ordering when comparing captions. The source mix is inherited, including 2,751 MAESTRO examples (68.8%). A caption comparison on this pilot is therefore weighted toward piano recordings. No new validation partition accompanies this training-only layer. Use the existing V2 evaluation partitions for their stated purposes. No audio rendering, model training or changes to frozen calibration were involved.
