# DeepMUSHRA corrective captions and extrapolated quality pilot

The main training file contains 2,000 unique V2 pairs. Its supervision is 200 exact identities and 450 each of LP, SH, UN and QN. All 859 reference clips come from the eligible mixed training split, covering 353 groups and 7 corpora. There are 366 reference clips represented by both LP and SH. Main-file targets reuse V2's mapped proxy or its 100-point identity convention.

| File under `release/` | Description |
|---|---|
| `main.rubric.jsonl` | 2,000 pairs in the fixed 10% / 22.5% / 22.5% / 22.5% / 22.5% training mix. |
| `main.metadata.jsonl` | Matching IDs, waveform evidence, prior caption, new description, review receipts and full parent record. |
| `supplement.rubric.jsonl` | 100 additional changed pairs with experimental extrapolated rubric scores. |
| `supplement.metadata.jsonl` | Matching targets, mathematical rule, calibration limits, parameter, seed, measurements, paths, mask where applicable, hashes and source provenance. |
| `SHA256SUMS` | Checksums of the four exports. |

Paths are absolute NNN paths. Every training input has two audio entries in reference/processed order and the same pinned rubric prompt. The assistant response has degradation_type, description and the rounded mushra_score. Store targets and receipts outside model inputs. Human MUSHRA and perceived severity are unknown. The supplement uses different training reference clips from the main file. Combining the files naively changes the class proportions. Preserve the 10% identity and 22.5% per changed family in the sampler if using the supplement during continuation. With uniform sampling inside each class, per-row probabilities are 0.10/200 for identity, 0.225/490 for SH, and 0.225/470 each for LP, UN and QN. If both files are simply concatenated and sampled uniformly, identity exposure becomes 9.52%. The existing mixed validation manifest and the team's held-out evaluation portal retain their roles.

## Extrapolated targets

| Family | Rubric bin | Pairs | Target scores | Physical settings | Median observed signal measure |
|---|---|---:|---|---|---|
| LP | Bad | 20 | 10, 13, 16, 19 | 3439–4538 Hz passband edge | Upper band energy change, -62.74 dB |
| QN | Bad | 20 | 14, 16, 18, 19 | 0.423–1.914 dB added-noise SNR | Measured waveform SNR, 1.32 dB |
| SH | Bad | 20 | 16, 17, 18, 19 | 0.861–0.938 hole probability | Extra attenuation in selected versus adjacent retained regions, 18.94 dB |
| SH | Excellent | 20 | 81, 83, 85, 87 | 0.033–0.082 hole probability | Extra attenuation in selected versus adjacent retained regions, 11.30 dB |
| UN | Bad | 20 | 10, 13, 16, 19 | 506–792 Hz crossover | Loss of tonal peak contrast, 8.76 dB |

Endpoint extension is versioned as `tails-v1`. Let p0,q0 be the nearest terminal parameter and quality, and p1,q1 the adjacent knot. Let m=(q1-q0)/(p1-p0). LP, SH and QN use p=p0+(q-q0)/m. UN uses p=p0*exp((q-q0)/(m*p0)), a positive-frequency tail that matches both the value and first derivative at 3 kHz. The straight-line UN results are negative at every requested Bad score. Its metadata includes both results. The log-frequency assumption is a choice with no listener validation. SH settings are restricted to (0,1); a linear extension with zero probability cannot represent a changed excellent example. QN uses the original waveform-SNR operator. Whole-waveform clipping, numerical no-ops, missing in-band signal evidence and failed contrast checks are rejected.

The last segment constrains the slope at its endpoint. It does not establish what people would score farther out. UN is the longest extrapolation in proxy points. The supplement contains 100 reused reference WAV paths and 200 new WAVs (processed and residual). All saved residuals in this extension round-trip exactly. No scores or audio from held-out ODAQ or DAPS were used. The frozen mapping and original dataset are intact.

## Caption construction

Selection starts with eligible training IDs, separates supplement references, checks disjointness against known mixed-development groups, parent hashes and reference IDs, and tests pair-specific evidence on the saved 44.1 kHz waveforms. The objective filters require broad upper loss and preserved lower energy for LP, at least 5 dB of extra attenuation in selected versus nearby retained active regions for SH, more than 2 dB loss of reference tonal peak contrast for UN, and signal-shaped addition with correct waveform SNR and positively tracking noise envelope for QN. Identities use the same verified audio twice. Actual numerical gates are in `code/evidence.py`. They define eligibility for describing a contrast; human audibility was not tested.

The pinned Qwen3-32B writer receives measured evidence. A text-only pass reads captions without true labels or scores, and a separate pass checks scope and naturalness against the evidence-supported fact statement. Both passes use the same teacher, so they are not independent human or model judgments. The scope checks require both a direction and an artifact-specific contrast. Descriptions with unsupported strength adjectives, undirected comparisons, or a noise overlay in a replacement claim are excluded. A minimal edit may remove a degree adjective. Each exact revised sentence receives all three reviews and retains its preceding wording and reason in the sidecar. Eligible original V2 prose can be retained. A dedicated copy-editing pass checks grammar and ordinary listening vocabulary. Its calibration and the earlier combined-style false rejections are recorded in reports/style_controls_v2.json and reports/caption_controls.json. An explicitly marked authored reserve is possible for supplemental cells. Targets include {'authored': 3, 'teacher': 1659, 'edited': 220, 'retained': 18, 'identity': 200}. The review and the comparison screen apply to the main set and supplement together. The two-pass teacher and objective checks still permit missed errors.

Normalized exact matches, word unigram/bigram TF–IDF cosine ≥0.72, character 3–5-gram TF–IDF cosine ≥0.76 and MiniLM sentence cosine ≥0.78 are excluded across artifact classes. The final combined screen tested 1,733,600 cross-family pair comparisons and found zero remaining flags. A separate blind comparison reviewed all 3,302 final near-neighbor caption pairs in the shortlist. This covers every cross-family text pair with sentence cosine at least 0.70 plus the highest 24 per family combination where available. Earlier selections yielded 15 vetoed combinations; none survives in the final files. The pairwise reviewer alone detected the intended decision on 11/12 challenge cases, missing a tonal-replacement paraphrase. The full procedure, including the independent reading of each caption’s acoustic claim by the same teacher, passed 12/12. The final evidence and data hashes are bound in reports/release_verification.json. These operational thresholds measure wording and embedding proximity. They cannot prove that all readers would interpret each pair of descriptions differently. Reuse of wording within a class is allowed, with a maximum of 12 rows per exact changed-class caption. Automated source/evidence selection and the shared teacher can bias phrasing and clip selection.

## Example exported targets

| File | Family | Integer proxy | Pair ID | Description |
|---|---|---:|---|---|
| main | LP | 56 | d86a06b24c7daf7222898c14 | The top end feels rolled off, with a gradual loss of brightness, while the lower range stays full and consistent. |
| main | QN | 77 | 8f86e58bfe7aab406ac4e291 | A hushed layer of grain sits on top, growing more present as the main sound swells. |
| main | SH | 25 | 9b7434c614aa71fa117abfc8 | Some upper parts are thinned or missing, while nearby detail in the same range remains present. |
| main | UN | 46 | e3e88a693ca85b5865b8e104 | The sharper, ringing tones are less distinct and take on a blurrier, noisier character where they once stood out clearly. |
| main | none | 100 | 5d6d2cad1845776d5129e87e94efb35f | The sound is identical in both clips. |
| supplement | LP | 13 | 5fa7b8fa97bb2af60971947f | The upper end rolls off smoothly, dulling sharpness while the lower tones remain full and steady. |
| supplement | QN | 19 | 2a82e084d868fc181a2ee9ee | There is extra noise over the sound that is already there. The two rise and fall together. |
| supplement | SH | 19 | cbee8c544386fa611cc0a7f9 | The upper sound feels selectively thinned—some bright details are missing while others in the same range remain, creating a patchy, uneven texture. |
| supplement | SH | 81 | d5faf6f3ae2752513b91692c | Parts of the upper sound are less present, but nearby upper detail remains. The thinning is uneven among close frequencies. |
| supplement | UN | 19 | 5ddbd4b249633ceae10af12d | Pitched elements become less distinct, their clear resonance softening into a blurrier, noisier character where once there was precise tonal focus. |

## Verification

All 2100 exported pairs passed schema, join, split, audio ordering, identity and waveform checks. The actual ms-swift DAC loader and collator passed 40 stratified fixtures. `reports/selection.json` gives per-family maximum similarities, counts, source coverage and corpus distribution. `reports/verification.json` gives artifact and quality cells and file hashes. `reports/extrapolation.json` identifies knots, target settings, rejection counts and inverse checks. Preserve the trained V2 checkpoint as the baseline when testing continuation on unseen recording groups. Evaluate changes to descriptions, artifact classification, identity and score behavior separately. No model training was performed.
