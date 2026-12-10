# Why V2 replaced 441,309 captions

**The evidence supports reviewing these captions. It does not justify discarding every sentence in all 441,309.** The exporter replaces the entire description when even one review flag survives. A single flag caused 303,618 substitutions; in 207,359 cases that flag was listening-related wording alone. No caption passed the code’s high-confidence contradiction gates. A separate phrase-and-measurement screen found existing acoustic wording worth preserving in 191,497 of the replacements.

This investigation replayed both released functions on every accepted V1 caption and its indexed signal measurements. All first-pass decisions matched the published audit, and all final decisions and flags matched the SQLite index by stable pair ID. The examples below were checked against both the V1 assistant target and the released V2 SFT target. All alternative-policy figures are dry-run counts. No alternative captions were generated.

## Which population does “half” refer to?

| Caption population | Accepted teacher captions | Original wording | Template after review | High-confidence repairs |
| --- | --- | --- | --- | --- |
| All V1 accepted | 999,773 | 495,848 (49.60%) | 503,925 (50.40%) | 0 |
| Eligible V2 train | 871,996 | 431,043 (49.43%) | 440,953 (50.57%) | 0 |
| Eligible V2 validation | 709 | 353 (49.79%) | 356 (50.21%) | 0 |
| Eligible V2 combined | 872,705 | 431,396 (49.43%) | 441,309 (50.57%) | 0 |

V1 has 1,000,000 changed audio pairs. Its 227 missing teacher captions were rejected upstream. Among eligible pairs, 179 have a technical-only target for that reason. They are separate from the 441,309 substitutions. The 25,892 virtual identities use a deterministic identity statement and are outside the caption denominators.

| Eligible family | Accepted LLM captions | Reused | Substituted | Only one flag |
| --- | --- | --- | --- | --- |
| LP | 217,701 | 119,971 | 97,730 (44.89%) | 83,384 |
| SH | 217,802 | 99,823 | 117,979 (54.17%) | 73,809 |
| UN | 219,382 | 162,477 | 56,905 (25.94%) | 51,172 |
| QN | 217,820 | 49,125 | 168,695 (77.45%) | 95,253 |

### Supervision in the chosen 10% pilot

| Artifact (900 each) | Original wording | Template after review |
| --- | --- | --- |
| LP | 497 | 403 (44.78%) |
| SH | 414 | 486 (54.00%) |
| UN | 608 | 292 (32.44%) |
| QN | 184 | 716 (79.56%) |

The 4,000-row pilot includes 400 identity statements, 1,703 original teacher descriptions and 1,897 technical substitutions. Of the 900 QN exposures, 716 use templates, versus 292 for UN. Equal family exposure therefore leaves a family-dependent difference in target language. This is a plausible text-supervision confound; its effect on a trained model has not been measured.

## How a flag becomes a training target

1. `scripts/captions.py::review` scans lowercase text and selected measurements. A direct error sets `repair`; otherwise any warning sets `review`. An empty set yields `reuse`.
2. `scripts/grounding.py::evaluate` scans original text again. It carries warnings forward, can clear one frequency warning, and checks additional claims sentence by sentence. First-pass repairs return immediately.
3. Both passes select the entire original description only for `reuse`. Both `review` and `repair` select `metadata.descriptions.technical`. The SFT exporter reads that chosen target after source filtering. Teacher confidence, prior teacher status and number of warnings do not independently change this decision. The published implementation has no clause-preserving edit or regeneration step.

| First → final action | All accepted | Eligible |
| --- | --- | --- |
| reuse->reuse | 368,332 | 321,060 |
| reuse->review | 37,409 | 33,199 |
| review->reuse | 127,516 | 110,336 |
| review->review | 466,516 | 408,110 |

## Final flag counts and percentages by artifact

Every cell uses all accepted teacher captions of the corresponding artifact within the indicated scope as its denominator. The All column uses all accepted captions in that scope. Flags overlap. Zero rows are implemented predicates.

### V2-eligible captions

| Final flag | LP | SH | UN | QN | All |
| --- | --- | --- | --- | --- | --- |
| `exact_identity_on_changed_pair` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `explicit_wrong_operator` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `lowpass_direction` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `explicit_mask_majority` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `listening_claim` | 79,790 (36.65%) | 86,691 (39.80%) | 39,313 (17.92%) | 129,517 (59.46%) | 335,311 (38.42%) |
| `specific_sound_or_distortion` | 1,311 (0.60%) | 2,637 (1.21%) | 1,748 (0.80%) | 1,536 (0.71%) | 7,232 (0.83%) |
| `source_attribution` | 11,366 (5.22%) | 10,733 (4.93%) | 4,940 (2.25%) | 22,222 (10.20%) | 49,261 (5.64%) |
| `specific_extent` | 5,332 (2.45%) | 3,563 (1.64%) | 715 (0.33%) | 11,727 (5.38%) | 21,337 (2.44%) |
| `frequency_scope` | 0 (0.00%) | 50,260 (23.08%) | 1,654 (0.75%) | 31,451 (14.44%) | 83,365 (9.55%) |
| `severity_unverified` | 1,754 (0.81%) | 3,420 (1.57%) | 1,779 (0.81%) | 4,140 (1.90%) | 11,093 (1.27%) |
| `tonal_contrast_direction` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `tf_fraction_direction` | 9 (0.00%) | 12 (0.01%) | 30 (0.01%) | 252 (0.12%) | 303 (0.03%) |
| `extent_or_detection_needs_review` | 13,685 (6.29%) | 8,152 (3.74%) | 12,818 (5.84%) | 51,019 (23.42%) | 85,674 (9.82%) |

### All accepted V1 captions

| Final flag | LP | SH | UN | QN | All |
| --- | --- | --- | --- | --- | --- |
| `exact_identity_on_changed_pair` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `explicit_wrong_operator` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `lowpass_direction` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `explicit_mask_majority` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `listening_claim` | 91,345 (36.56%) | 97,773 (39.12%) | 45,837 (18.34%) | 148,011 (59.20%) | 382,966 (38.31%) |
| `specific_sound_or_distortion` | 1,447 (0.58%) | 2,860 (1.14%) | 2,023 (0.81%) | 1,707 (0.68%) | 8,037 (0.80%) |
| `source_attribution` | 12,251 (4.90%) | 11,648 (4.66%) | 5,292 (2.12%) | 23,169 (9.27%) | 52,360 (5.24%) |
| `specific_extent` | 6,203 (2.48%) | 3,920 (1.57%) | 842 (0.34%) | 13,559 (5.42%) | 24,524 (2.45%) |
| `frequency_scope` | 0 (0.00%) | 59,072 (23.64%) | 1,946 (0.78%) | 37,895 (15.16%) | 98,913 (9.89%) |
| `severity_unverified` | 2,028 (0.81%) | 3,736 (1.49%) | 2,117 (0.85%) | 4,601 (1.84%) | 12,482 (1.25%) |
| `tonal_contrast_direction` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `tf_fraction_direction` | 10 (0.00%) | 14 (0.01%) | 33 (0.01%) | 370 (0.15%) | 427 (0.04%) |
| `extent_or_detection_needs_review` | 15,605 (6.25%) | 9,296 (3.72%) | 14,786 (5.91%) | 56,637 (22.65%) | 96,324 (9.63%) |

### First-pass warnings before second-pass grounding, all accepted captions

| Initial warning | LP | SH | UN | QN | All |
| --- | --- | --- | --- | --- | --- |
| listening_claim | 91,345 (36.56%) | 97,773 (39.12%) | 45,837 (18.34%) | 148,011 (59.20%) | 382,966 (38.31%) |
| specific_sound_or_distortion | 1,447 (0.58%) | 2,860 (1.14%) | 2,023 (0.81%) | 1,707 (0.68%) | 8,037 (0.80%) |
| source_attribution | 12,251 (4.90%) | 11,648 (4.66%) | 5,292 (2.12%) | 23,169 (9.27%) | 52,360 (5.24%) |
| specific_extent | 6,203 (2.48%) | 3,920 (1.57%) | 842 (0.34%) | 13,559 (5.42%) | 24,524 (2.45%) |
| frequency_scope | 0 (0.00%) | 227,586 (91.06%) | 38,828 (15.53%) | 37,895 (15.16%) | 304,309 (30.44%) |
| severity_unverified | 2,028 (0.81%) | 3,736 (1.49%) | 2,117 (0.85%) | 4,601 (1.84%) | 12,482 (1.25%) |

Each first-pass direct-error flag had zero matches. The remaining three sentence-level flags are introduced by the second pass. Eligibility-specific first-pass counts are in the machine-readable census.

The next table shows the independent effect of each warning. Disabling that warning alone would remove review for this many eligible captions with all other decisions fixed. This is a policy sensitivity count. It does not measure caption accuracy.

| Only surviving flag | LP | SH | UN | QN | Eligible total |
| --- | --- | --- | --- | --- | --- |
| listening_claim | 66,922 | 44,809 | 34,386 | 61,242 | 207,359 |
| specific_sound_or_distortion | 700 | 1,534 | 1,352 | 256 | 3,842 |
| source_attribution | 5,535 | 5,232 | 3,891 | 6,075 | 20,733 |
| specific_extent | 2,567 | 1,344 | 147 | 3,575 | 7,633 |
| frequency_scope | 0 | 15,235 | 1,026 | 6,297 | 22,558 |
| severity_unverified | 646 | 1,085 | 550 | 444 | 2,725 |
| extent_or_detection_needs_review | 7,014 | 4,570 | 9,820 | 17,364 | 38,768 |

## Meaning of each flag

| Flag | What it tests and how to interpret it |
| --- | --- |
| exact_identity_on_changed_pair | Direct contradiction candidate. Specified digital-equality wording on a known changed pair. The regex has no negation check. |
| explicit_wrong_operator | Direct contradiction candidate. An explicit processing verb names another one of the four operators. Resemblance to an effect is a different claim. |
| lowpass_direction | Direct contradiction candidate. LP text says processing boosts or amplifies upper/high frequencies. |
| explicit_mask_majority | Direct contradiction candidate. Explicitly selected/masked a majority of TF cells or bins while the logged selection fraction is below 0.5. |
| listening_claim | Possible unsupported perception. “Noticeable”, “perceptual impact” and qualified mentions of audibility can match. Neither hedging nor polarity is checked. |
| specific_sound_or_distortion | Possible unsupported acoustic inference. Naming or denying clipping, distortion, hiss, crackling, silence or glitches can trigger the same flag. |
| source_attribution | Content/scope screen. Words such as “speech” and “piano” match even when compatible with source metadata. No source-tag mismatch test. |
| specific_extent | Precision/style screen. A number with a matched unit or wording such as “throughout” is sufficient. It does not compare the stated extent with a measurement. |
| frequency_scope | Band/scope screen. High/low-frequency phrases in SH, UN and QN trigger the first pass. The second pass can clear high-band SH/UN descriptions. It has no corresponding QN clearance. |
| severity_unverified | Possible unsupported perceptual severity. Matches terms including “severe” and “indistinguishable”, including in “not severe”. Quality proxy values are not human severity judgments. |
| tonal_contrast_direction | Measurement conflict when both UN contrast changes oppose a claimed direction by more than 0.25 dB. Only a narrower unhedged, unqualified subset can become a repair. |
| tf_fraction_direction | Measurement conflict under two TF coverage definitions. Repair further requires no listed hedge and explicit cells/bins. “Content” and “regions” alone remain review. |
| extent_or_detection_needs_review | Wording/precision or perception screen. Phrases including “half of”, “at around” and “detectable” suffice. The rule does not resolve their referent. |

Style/scope means that vocabulary alone raises the flag. It does not establish that the claim is false. A hedged perceptual inference can also be appropriate for an explicitly uncertain target while remaining unverifiable from metadata. The exact regexes, case handling, bounds, negation behavior and decision order are reproduced at the end.

## Why the repair count was zero

Each of the four first-pass error predicates matched zero captions. Of 20,297 UN sentences matching exactly one directional expression, zero met the opposing-direction criterion on both measurements. Of 9,101 sentences matching a TF majority/minority expression, 427 conflicted with both logged fractions. All 427 lacked the explicit TF cells/bins wording required by the promotion gate. This explains the zero automated repairs. It does not establish zero factual errors. A reference to “most of the content” could mean processing support, measurable magnitude change, energy or perceptual prominence.

| Opposing TF sentence | Names TF cells/bins | Other TF wording |
| --- | --- | --- |
| No listed hedge | 0 | 343 |
| Contains listed hedge | 0 | 84 |

## A hierarchy that preserves natural-language supervision

Two routing scenarios answer different questions. The incremental scenario accepts V2’s current reuse decisions provisionally and reopens the 441,309 substitutions. The strict sensitivity analysis applies the same new phrase screen to every caption. Neither tests human audibility or produces new captions.

### Reopen the published substitutions

| Potential route | LP | SH | UN | QN | Total |
| --- | --- | --- | --- | --- | --- |
| 1. Retain full wording under strict screen | 0 | 0 | 0 | 0 | 0 (0.00%) |
| 2. Preserve an original measured acoustic phrase | 66,877 | 60,319 | 3,642 | 60,659 | 191,497 (43.39%) |
| 3. Consider constrained regeneration | 30,853 | 57,660 | 53,263 | 108,036 | 249,812 (56.61%) |
| 4. Template immediately for insufficient evidence | 0 | 0 | 0 | 0 | 0 (0.00%) |

Across **all 872,705 eligible accepted originals**, the incremental scenario would provisionally retain 431,396 whole captions, send 191,497 flagged originals to minimal editing, and assign 249,812 to a possible constrained retry. Zero lack the basic operator evidence needed to attempt a retry. The number that would ultimately need a template **after** an edit or retry fails is unknown. The 179 eligible audio pairs missing original captions are a separate decision. Existing no-flag originals have not been semantically certified.

### Rescreen every eligible original with the strict phrase rules

| Potential route | LP | SH | UN | QN | Total |
| --- | --- | --- | --- | --- | --- |
| 1. Retain full wording under strict screen | 0 | 0 | 0 | 0 | 0 (0.00%) |
| 2. Preserve an original measured acoustic phrase | 132,274 | 91,219 | 18,110 | 73,880 | 315,483 (36.15%) |
| 3. Consider constrained regeneration | 85,427 | 126,583 | 201,272 | 143,940 | 557,222 (63.85%) |
| 4. Template immediately for insufficient evidence | 0 | 0 | 0 | 0 | 0 (0.00%) |

Applied to all 999,773 V1 originals, including ineligible sources, the four strict routes count 0, 361,228, 638,545, 0 respectively. The closed wording rules accepted zero complete captions unchanged. This is a limit of the screen, not evidence that every original requires a rewrite.

**What counted as salvageable.** The screen locates an original, contiguous acoustic phrase and checks a corresponding signal fact. For LP/SH, upper-frequency reduction wording requires aggregate energy above 10 kHz to fall by more than 0.1 dB. SH also accepts selected-band removal wording when the operator zeroed bins, the mask is nonempty and reconstructed selected-cell energy fell. For UN, a phrase about lower tonal contrast/peak prominence requires both contrast statistics to fall by more than 0.25 dB. For QN, added-noise wording requires the additive operator, finite measured SNR and nonzero residual. A clause with one of the listed polarity reversals is skipped. Whole-caption retention additionally requires every remaining word to fit a closed list of framing/connective language. The next route requires at least one supported span, even when the rest of the sentence would need editing. A populated operator record, technical target and positive finite residual make a future constrained retry possible.

These are measured **routing opportunities**. A supported span can occur inside an ambiguous sentence and removing other clauses may require a grammatical edit. The aggregate high band does not validate narrower frequency ranges. Small changes, uncommon paraphrases and plausible descriptions outside the lexicon can be missed. The two dB thresholds are analysis choices rather than thresholds of hearing. The original V2 zero-flag rule can also retain generic quality language. Neither screen estimates textual accuracy.

**Proposed authoring policy.** First retain original sentences whose material claims are supported. For mixed sentences, preserve the supported acoustic clause and remove unsupported listener severity, exact timing or source attribution. Where no reliable statement survives, give a constrained teacher the operator, permitted directions of change, measured scope and denominator, and an explicit list of unknowns. Ask for a short description in ordinary language, with one evidence pointer per acoustic clause in a separate sidecar. Allow a clearly hedged perceptual possibility only when tied to an acoustic fact. Reject unsupported claims individually and prefer a template only when the metadata or a bounded retry cannot support a reliable description. A future pilot can measure edit yield, evidence consistency, retry success and whole-template rate automatically. No listening or human-review gate was applied here.

## Matched examples from eligible training rows

### Retained wording · UN · `b7810fd97b7224b0906db6da`

V1 assistant text

> The processed audio shows a slight reduction in tonal prominence and a small amount of spectral modification, leading to a subtle deviation from the reference.

**Metadata.** Crossover 6966.97 Hz. Reference-peak mean contrast 12.721 → 5.808 dB. Selected-contrast p95 8.566 → 6.029 dB. **First-pass flags** — none. **Final flags** — none.

**V2 assistant text** — published unchanged.

An empty flag list selects the original wording. It does not attest to every adjective.

### High-band warning cleared · SH · `fac422a8086e1dc46fcedc07`

V1 assistant text

> The processed audio shows a subtle reduction in clarity and fullness compared to the reference, likely due to the manipulation of higher frequencies. The change is minor but may affect the perceived brightness of the sound.

**Metadata.** Start 4000 Hz, hole probability 0.1562, selected TF cells 12.74%, selected-cell energy change -11.932 dB, energy change above 10 kHz -0.714 dB. **First-pass flags** — frequency_scope. **Final flags** — none.

**V2 assistant text** — published unchanged.

The second pass cleared the frequency-scope warning using the operator setting. It did not verify the claimed quality impact.

### Upper-band acoustic evidence · LP · `ba5d645096342c1052e58b55`

V1 assistant text

> The processed audio exhibits a reduced presence in higher frequencies compared to the reference, with a noticeable absence in the upper spectral range, while lower frequencies remain largely unchanged. This results in a mellowed tonal character.

**Metadata.** Passband edge 10592.66 Hz. Energy change above 10 kHz -5.494 dB. **First-pass flags** — listening_claim. **Final flags** — listening_claim.

Published V2 assistant text

> Low-pass filtering has a passband edge of 10.59 kHz.

“Reduced presence in higher frequencies” is a candidate to preserve. The word “noticeable” alone was enough to replace the whole original.

### Source noun in a supported spectral description · SH · `fb07ba5c84acdd1d790430e8`

V1 assistant text

> The processed audio has a subtle reduction in high-frequency content compared to the reference, which may lead to a slightly less detailed or vibrant perception of the speech signal.

**Metadata.** Start 4000 Hz, hole probability 0.1416, selected TF cells 11.60%, selected-cell energy change -12.322 dB, energy change above 10 kHz -1.588 dB. **First-pass flags** — frequency_scope, source_attribution. **Final flags** — source_attribution.

Published V2 assistant text

> Random spectral bands above 4 kHz are zeroed with per-band/block probability 14.2%.

The source noun triggered replacement even though the original also describes a measured reduction in high-frequency energy.

### Tonal contrast and perceptual wording · UN · `45d82248462e7027282612aa`

V1 assistant text

> The processed audio shows a slight reduction in tonal contrast and a small amount of spectral energy adjustment, with a moderate presence of modified time-frequency regions, suggesting a subtle but detectable deviation from the reference in overall clarity and tonal balance.

**Metadata.** Crossover 3000.00 Hz. Reference-peak mean contrast 13.219 → 1.065 dB. Selected-contrast p95 8.277 → 5.360 dB. **First-pass flags** — none. **Final flags** — extent_or_detection_needs_review.

Published V2 assistant text

> Peak-selected bands above 3.00 kHz are replaced with envelope-shaped noise.

Both contrast statistics support the directional claim. The word “detectable” is on the review list.

### Negated severity · SH · `c96f84fbfed26ff745a2740e`

V1 assistant text

> The processed audio shows a subtle reduction in clarity and presence compared to the reference, with a mild impact on the overall quality that remains noticeable but not severe.

**Metadata.** Start 4000 Hz, hole probability 0.1000, selected TF cells 8.27%, selected-cell energy change -10.933 dB, energy change above 10 kHz -0.657 dB. **First-pass flags** — listening_claim, severity_unverified. **Final flags** — listening_claim, severity_unverified.

Published V2 assistant text

> Random spectral bands above 4 kHz are zeroed with per-band/block probability 10.0%.

“Not severe” matches the severity keyword. Negation is not resolved by that predicate.

### Which time-frequency denominator? · QN · `3d951609765eb3133b926f35`

V1 assistant text

> The processed audio has a noticeable reduction in clarity and dynamic contrast compared to the reference, likely due to the addition of noise that affects most of the time-frequency content.

**Metadata.** Measured SNR 4.38 dB, noise-support TF fraction 44.98%, measured changed fraction 31.55%. **First-pass flags** — listening_claim. **Final flags** — extent_or_detection_needs_review, listening_claim, tf_fraction_direction.

Published V2 assistant text

> Local spectral-shaped noise is added at a target waveform SNR of 4.38 dB.

The support and measured-change fractions answer different questions. The additive-noise clause is independently supported.

### Retry candidate · QN · `2ae03d24dba59046e475fa0e`

V1 assistant text

> The processed audio shows a moderate deviation from the reference in spectral and energy characteristics, with some perceptual impact suggested by the quality estimate, though the extent remains uncertain for this sample.

**Metadata.** Measured SNR 12.07 dB, noise-support TF fraction 47.57%, measured changed fraction 19.43%. **First-pass flags** — listening_claim. **Final flags** — listening_claim.

Published V2 assistant text

> Local spectral-shaped noise is added at a target waveform SNR of 12.07 dB.

This text lacks an explicit added-noise phrase. A constrained teacher could describe the applied additive change without inferring a quality rating.

## Reproduction and exact predicates

The published detection functions are `scripts/captions.py::review` and `scripts/grounding.py::evaluate`. The SFT exporter is `scripts/exports.py::export` in the V2 root. The separate NNN investigation directory is `/scratch/tingyup2/projects/AudioLM/documentation-review/v2-fallback-20261129/`. Run `PYTHONDONTWRITEBYTECODE=1 python investigate.py` there with the project environment. It opens the V2 SQLite file in read-only immutable mode. Its `evidence.json` contains first/final flags, sole flags, train/validation cross-tabs, examples and checked input hashes. The GitHub aggregate companion contains counts and fingerprints only. [Machine-readable census](v2_caption_fallback_counts.json) · [Training views and paths](deepmushra_v2_training_views.md)

### Exact published rules in execution order

~~~python
def review(description,m):
    d=description.lower();a=m['degradation']['artifact_type'];met=m['measurements'];flags=[];errors=[]
    if re.search(r'\b(?:digitally identical|bit.identical|exactly identical|identical sample.for.sample)\b',d):errors.append('exact_identity_on_changed_pair')
    names={'LP':'low.pass filter','SH':'spectral holes','UN':'unmasked noise','QN':'quantization.like noise'}
    for other,pattern in names.items():
        if other!=a and re.search(r'(?:processed (?:with|by)|applied|introduces) (?:a |an )?'+pattern,d):errors.append('explicit_wrong_operator')
    if a=='LP' and re.search(r'(?:boosts|amplifies) (?:the )?(?:upper|high)[ -]frequenc',d):errors.append('lowpass_direction')
    if met.get('affected_tf_ratio',1)<.5 and re.search(r'(?:selected|masked) (?:over half|most|a majority) of (?:the )?time.frequency (?:cells|bins)',d):errors.append('explicit_mask_majority')
    if re.search(r'\baudib|\binaudib|noticeabl|perceptib|perceptual impact|sound[s]? (?:worse|better)',d):flags.append('listening_claim')
    if re.search(r'\b(clipp\w+|distort\w+|hiss|crackl\w+|silence|glitch\w+)\b',d):flags.append('specific_sound_or_distortion')
    if re.search(r'\b(singer|piano|guitar|instrument|speaker|vocals?|speech|drums?)\b',d):flags.append('source_attribution')
    if re.search(r'\b(?:\d+(?:\.\d+)?\s*(?:khz|hz|seconds?|ms|%)|majority|throughout|entire clip|always|never)\b',d):flags.append('specific_extent')
    if re.search(r'(?:lower|higher|low|high)[ -]frequenc',d) and a in ('SH','UN','QN'):flags.append('frequency_scope')
    if re.search(r'\b(severe|inaudible|imperceptible|transparent|barely audible|indistinguishable)\b',d):flags.append('severity_unverified')
    return ('repair' if errors else 'review' if flags else 'reuse'),sorted(set(errors+flags))
~~~

~~~python
def evaluate(d,a,m,params,prior,flags):
    if prior=='repair':return prior,flags,{}
    d=d.lower().replace('–','-').replace('‑','-')
    flags=set(flags);proof={};errors=[]
    if a in ('UN','SH') and 'frequency_scope' in flags and not re.search(r'\b(?:low|lower|mid|bass)',d):
        if (params.get('crossover_hz') or params.get('start_hz') or 0)>=3000:flags.remove('frequency_scope')
    for sentence in re.split(r'(?<=[.!?])\s+',d):
        hedge=re.search(r'\b(?:may|might|possibly|possible|uncertain|potential|perhaps|suggest\w*|appears?|seems?|not|no)\b',sentence)
        up=re.search(r'\b(?:increase|enhancement|boost) in tonal contrast\b|\btonal contrast (?:is |was |has )?(?:increased|heightened)\b',sentence)
        down=re.search(r'\b(?:reduction|decrease) in tonal contrast\b|\btonal contrast (?:is |was |has )?(?:reduced|decreased)\b',sentence)
        if a=='UN' and bool(up)!=bool(down):
            delta=[m.get(k+'_after',0)-m.get(k+'_before',0) for k in ('reference_tonal_peak_mean_contrast_db','selected_tonal_contrast_p95_db') if m.get(k+'_after') is not None and m.get(k+'_before') is not None]
            if len(delta)==2 and (max(delta)<-.25 if up else min(delta)>.25):
                flags.add('tonal_contrast_direction');proof['two_tonal_contrast_changes_db']=delta
                if not hedge and not re.search(r'perceived|in (some|certain|specific|a few)|at times|locally',sentence):errors.append('tonal_contrast_direction')
        major=re.search(r'(?:majority|most|more than half|over half) of (?:all |the )?(?:analyzed |measured |selected )?time[- ]frequency (?:cells|bins|regions|content|plane)',sentence)
        minor=re.search(r'(?:minority|less than half|under half) of (?:all |the )?(?:analyzed |measured )?time[- ]frequency (?:cells|bins|regions|content|plane)',sentence)
        if major or minor:
            fractions=[m.get('affected_tf_ratio'),m.get('measured_changed_tf_ratio')]
            if all(x is not None for x in fractions) and (max(fractions)<.45 if major else min(fractions)>.55):
                flags.add('tf_fraction_direction');proof['selection_and_magnitude_change_ratios']=fractions
                if not hedge and re.search(r'time[- ]frequency (cells|bins)',sentence):errors.append('tf_fraction_direction')
        if re.search(r'(?:most of|majority of|large portion of|much of|half of|unevenly distributed|most noticeable|at around|detectable)',sentence):
            flags.add('extent_or_detection_needs_review')
    return ('repair' if errors else 'review' if flags else 'reuse'),sorted(flags),proof
~~~

### Investigation-only phrase screen

The regexes below use Python syntax. The function computes a routing category and matched evidence spans in memory. It does not create a revised student caption.

~~~python
freq = re.compile('\\b(?:(?:reduc(?:tion|ed)|attenuat(?:ion|ed)|decreas(?:e|ed)|loss|less) (?:in |of )?(?:the )?(?:presence (?:of|in) (?:the )?)?(?:high(?:er)?|upper)[- ]frequenc(?:y|ies)(?: (?:energy|content|components?|presence))?|(?:reduc(?:tion|ed)|attenuat(?:ion|ed)|decreas(?:e|ed)|loss|less) (?:energy|content|components?|presence) (?:in|at) (?:the )?(?:high(?:er)?|upper)[- ]frequenc(?:y|ies)|(?:high(?:er)?|upper)[- ]frequenc(?:y|ies)(?: (?:energy|content|components?|presence))? (?:is |are |was |were |has been |have been )?(?:reduced|attenuated|decreased))\\b')
tonal = re.compile('\\b(?:reduction in|decrease in|reduced|lower|softening of) (?:the )?tonal (?:contrast|peak prominence)|\\btonal contrast (?:is |was |has been )?(?:reduced|decreased)\\b')
noise = re.compile('\\b(?:add(?:ed|itional) (?:locally |spectrally )?(?:shaped |noise-like )?noise|addition of (?:locally |spectrally )?(?:shaped )?noise(?:-like (?:energy|components|content))?|noise (?:was |is |has been )?added)\\b')
hole = re.compile('\\b(?:removal of|removed|zeroed|attenuated) (?:selected |some )?(?:high[- ]frequency (?:bands|components)|spectral bands|time[- ]frequency (?:bands|regions))\\b')
deny = re.compile('\\b(?:not|never|no|without|unchanged|absent|absence of|lack of|unaffected|increase in|boost in|instead of)\\b')
glue = re.compile('\\b(?:the|a|an|and|with|in|of|at|its|than|to|from|compared|relative|reference|original|processed|signal|audio|recording|shows|showed|exhibits|exhibited|has|had|there|is|are|was|were|it|undergoes|underwent|displays)\\b')
cut = re.compile('(?:[.,;:!?]|\\b(?:while|although|whereas|but|which|resulting|suggesting|leading to)\\b)')

def route(text,b):
    a=b['artifact'];m=b['measurements'];rules=[]
    hi=m['spectral_energy_change_db_by_band'].get('10000-22051Hz')
    if a in ('LP','SH') and hi is not None and hi<-.1:rules.append(freq)
    if a=='UN' and all(m.get(k+'_after') is not None and m.get(k+'_before') is not None and m[k+'_after']<m[k+'_before']-.25 for k in ('reference_tonal_peak_mean_contrast_db','selected_tonal_contrast_p95_db')):rules.append(tonal)
    if a=='SH' and b['parameters']['attenuation_db']=='zero' and m['affected_tf_ratio']>0 and m['selected_cell_energy_change_db_after_istft']<0:rules.append(hole)
    if a=='QN' and math.isfinite(m['measured_snr_db']) and b['relative_residual_energy']>0:rules.append(noise)
    hits=[];remaining=[]
    for unit in cut.split(text.lower()):
        if not unit.strip():continue
        leftover=unit
        if not deny.search(unit):
            for rule in rules:
                for match in rule.finditer(unit):hits.append(match.group())
                leftover=rule.sub(' ',leftover)
        remaining.append(glue.sub(' ',leftover))
    if hits:
        if not re.search(r'[a-z0-9]', ' '.join(remaining)):return 'retain_literal',hits
        return 'trim_candidate',hits
    # Existence of evidence for a constrained prompted retry. Its eventual success is unmeasured.
    if a in ART and b['parameters'] and b.get('technical') and math.isfinite(b['relative_residual_energy']) and b['relative_residual_energy']>0:return 'constrained_retry',[]
    return 'template_no_evidence',[]
~~~
