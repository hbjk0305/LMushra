# LP and SH caption overlap in DeepMUSHRA V2

## Finding

Screened every unique LP and SH pair in `mixed_dev_v1/train.caption.jsonl` on NNN. The main failure occurs when the clause-editing step accepts a true observation about reduced treble as sufficient supervision for spectral holes. A second failure occurs when regeneration supplies the right distinction in language more typical of a technical report than a listening description.

| Measure | LP | SH |
|---|---:|---:|
| Distinct training pairs | 97,410 | 97,179 |
| Distinct original caption strings in the current export | 34,959 | 32,499 |
| Pairs whose exact caption text occurs in the other family | 7,249 (7.4%) | 8,100 (8.3%) |
| Nearest other-family caption has TF–IDF cosine ≥0.90, 2,048 sampled pairs per family | 224 (10.9%) | 273 (13.3%) |
| Saved caption-only reviewer read upper-frequency loss with no band-gap cue | 97,410 | 36,156 (37.2%) |
| Saved caption-only reviewer read a band-gap cue | 0 | 61,023 (62.8%) |

There are 776 exact strings shared across LP and SH. For example, “The processed audio shows a reduction in high-frequency content compared to the reference.” appears in 403 LP and 391 SH training pairs. The cross-family lexical similarity medians for sampled SH pairs were 0.75 for the upper-loss-only subset and 0.18 for the band-gap subset. Lexical similarity measures shared wording; the saved semantic reader measures what the old automated policy thought a caption claimed. Neither establishes human confusion, audibility, acoustic detection performance, or listener style.

The published `sh_hf_only` regex flags 40,177 unique SH pairs (41.3%). It flags 7,153 rows for which the saved semantic reader assigned a gap cue, and misses 3,132 for which that reader assigned only upper loss. These are disagreements, not adjudicated errors. At balanced-epoch weighting the regex flags 40,395 of 97,695 SH exposures. A single keyword rate is unsuitable as a deletion rule.

## Where the overlap enters

| SH decision in the current generator | Distinct pairs | Upper loss without a gap cue | Fraction |
|---|---:|---:|---:|
| Kept published prose | 771 | 406 | 52.7% |
| Recovered original prose | 137 | 79 | 57.7% |
| Edited existing clauses | 49,212 | 35,505 | 72.1% |
| Regenerated, first or second attempt | 47,059 | 166 | 0.35% |

Clause edits account for 98.2% of the 36,156 ambiguous SH signatures. In regenerated SH prose, 37,358 of 47,059 rows (79.4%) contain at least one of the narrow technical word markers `cell(s)`, `time-frequency`, `post-reconstruction`, `after reconstruction`, or `aggregate`. This is a style screen. Regeneration is attempted on a selected subset, so the differences between rows do not measure a randomized prompt effect.

On this same cohort, the fraction of SH pairs whose normalized wording also occurred under LP was 3.75% for available original V1 text, 1.83% for the prior V2 target, and 8.41% for the current curated target. The original comparison excludes missing V1 captions. Templates, clause edits and repeated phrasing all change the diversity of each layer. These results favor targeted editing over rolling back an entire caption layer.

## What the generator sees

The production code lives under `production/phase1_real_speech_music_v2_curated_half_v1/code/`.

1. `curate.py:facts` maps a known operator and before/after measurements into short statements. LP and SH can both receive the same statements about lower aggregate middle-to-upper and top-band energy. SH also gets a statement about loss in selected cells when their reconstructed energy change is below −0.1 dB. The function does not derive which adjacent bands remain or how the selected pattern moves on signal-bearing frames.
2. `curate.py:assess` tries previous prose, original prose, and a clause edit before invoking the writer. A change to the writer instruction alone cannot reach an already accepted edit. The narrow writer brief is enabled for SH and QN. Its SH core mentions gaps among retained frequencies, but its optional detail is phrased in terms of selected regions after reconstruction. The writer style instruction also prohibits timing, even when a measured pattern changes over time.
3. `review_rules.py:supported` accepts an SH `upper_loss` claim when the top band's aggregate energy fell. This makes the caption factually permissible even when it describes an LP equally well. `claim_terms.py:SIGN` gives LP a broad `upper_loss` code with no separate code for coherent roll-off. Its cached read is blind to the source artifact, but it was part of the original selection process.
4. All 36,156 upper-loss-only SH rows had measured top-band attenuation exceeding 0.1 dB. Across upper-loss-only and gap-cued SH rows, median selected shares of eligible cells were **29.7% and 30.1%**, respectively. Median attenuation in selected cells after reconstruction was **12.34 and 12.46 dB**. The median mapped quality proxy was **51.61 in both**. The caption distinction is poorly explained by those aggregate summaries. This comparison does not establish equal perceptual impact or independence from content.

## One same-recording example

Across the unique training population, 21 reference clips each had at least one LP and one SH version with exactly identical prose (22 pair combinations). For a concrete example, we selected a deterministic pair preferring a quality-proxy difference of at most two points. Both versions of this EARS excerpt received the 403-LP/391-SH sentence above.

| Property | LP `ea113cdf9475e7bfe76a5977` | SH `aa3527a1ed03ca1e25152603` |
|---|---|---|
| Mapped quality proxy | 38.38 | 36.67 |
| Measured contrast | Above the stopband edge the active-cell energy fell 45.0 dB; below the passband edge it changed by less than 0.001 dB. | Within the upper band, selected active cells fell 15.6 dB while nearby unselected active cells fell 0.65 dB. |
| Evidence for a change over time | A fixed cutoff of 6.91 kHz was applied. | In 37 bands both mask states occurred on at least five reference-active frames each. Median within-band difference between states was 12.1 dB. |
| Proposed listening-style wording | “The bright edge is softer in the processed clip. The lower part is much the same.” | “Some of the bright detail still comes through, but parts of that upper sound seem thinner than in the reference.” |

These two captions are proposed examples written for this report. No listener or teacher produced them in this experiment. The signal checks used the generator's 2,048-point Hann STFT and 512-sample hop, the stored mask, verified file hashes and a reference magnitude floor 80 dB below peak. A neighboring unselected cell is within one nominal SH band width of a selected cell in the same frame. Measurements are energy-weighted and describe signal differences, not detection thresholds. On this SH example, selected active cells accounted for only 1.29% of total reference spectral energy.

![Attenuation relative to the reference for the LP and SH examples](same_reference_attenuation.png)

## Proposed changes

Keep the existing operator, teacher and rubric JSON schema. In the curation stages, separate three decisions:

- **Factual support.** Compute an evidence card from the saved reference, processed signal, and SH mask. Compare signal-bearing selected and neighboring retained bands after reconstruction. Within the same band, check both mask states across active frames before allowing a shifting or returning-detail claim. For LP, compare reference-active energy below the passband and above the stopband. Keep the noise floor, occupied-band count, reference-energy support and numerical evidence in the sidecar. Weak or inconclusive evidence should produce an abstention for a diagnostic caption.
- **Distinguishing detail.** Apply a caption-only reader to every kept, recovered, edited and generated candidate. Give it four readings: broad high-end roll-off, selective losses among retained detail, shared upper loss/ambiguous, or unsupported/other. Then compare its reading to the evidence card. Send an ambiguous SH edit back to the writer; apply the reciprocal check to LP. Preserve the original caption and the reason in the sidecar. Do not infer an artifact from the prose for the rubric label.
- **Listening style.** Rephrase the verified acoustic cue once in ordinary language. A second reader can flag implementation jargon, broken grammar, sweeping time claims and invented content, with explicit reasons. A keyword can prioritize review, but wording such as “gaps” alone cannot pass it. Keep the score proxy, target index and exact settings out of the prose-generation prompt. Preserve the rounded proxy separately in the rubric score field.

The proposed writer and reviewer instructions, with positive and negative controls, are in [pilot_policy.md](pilot_policy.md). The selection in `pilot_ids.jsonl` contains 200 SH pairs (28–29 per corpus) across 119 source groups and 50 LP controls on the same references as selected SH examples, within five mapped quality points. It oversamples regex/semantic disagreements and is not a prevalence sample. These rows are a pilot worklist. No corpus descriptions have been regenerated or rejected.

For a matched pilot, run the same 250 IDs through the existing recipe, a wording-only change with the existing gate, and an evidence-card + contrastive-gate route. For the third route hide old brightness-only prose on regeneration. Evaluate the original and replacement captions in randomized order with an independent blind reader using the four choices above. Report grounded contrast, ambiguous/abstained, unsupported claims, grammar or jargon, target-text duplication and retention by corpus/nominal level. Compare against same-reference LP foils, including negations and captions that mention a “gap” without supported selective loss. A text-classifier accuracy gain alone can reward a giveaway word. If a resulting caption subset is sampled for SFT, report actual LP/SH exposure and unique reference coverage. Human listening would still be needed for a claim of human-verified perceptual accuracy.

## Reproduction and outputs

```bash
cd /scratch/tingyup2/projects/AudioLM/experiments/captions/lp_sh_training_screen_20261207
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
../../../envs/annotation-loader-smoke-v1/bin/python screen.py
../../../envs/production-py310/bin/python paired_evidence.py
MPLCONFIGDIR="$PWD/.plot-cache" ../../../envs/production-py310/bin/python figure.py
python3 pilot.py
```

`summary.json` contains full class, action, corpus, nominal-level and quality-bin summaries and matched examples. `pair_screen.jsonl.gz` contains the production pair ID, artifact, action, normalized text hash, cached reader signature, rubric flag and exposure weight. `same_reference_evidence.json` records the example measurements; `style_and_pilot.json` records the pilot and style-screen counts.

Each unique row was matched by stable pair ID, reference path ID and exact published assistant caption. Semantic signatures were matched to the receipt of the accepted action and the hash of the exact final caption, reader instruction and pinned teacher revision. All rows in the two classes had a receipt. Near matches used a deterministic hash sample of 2,048 pairs per class against **all** distinct normalized strings in the other class, with word unigram/bigram TF–IDF cosine, nuisance words removed and sublinear term frequency. The 0.90 threshold is a descriptive lexical threshold. These are training-only measurements, with no external or development data, model fitting on audio, or changes to published manifests.
