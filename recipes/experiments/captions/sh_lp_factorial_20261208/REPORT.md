# Spectral holes, bandwidth loss, and corrective fine-tuning

**Decision.** Add lower-start SH to a small training experiment alongside existing 4 kHz SH. The current corrective release improves the descriptions but still places every hole above 4 kHz. For single-label training, use the same bandwidth-limited reference on both sides of a comparison and add holes to just the processed side. Use clean-reference LP+SH pairs to test co-occurrence or explicitly target multiple effects. Their dominant perceptual artifact and quality are unknown.

## What the released training data contain

| Population on NNN | SH coverage | Observed design |
|---|---:|---|
| V2 base audio index | 250,000 out of 1,000,000 | All start at 4 kHz. Probability 0.10–0.70. |
| V2 curated-half mixed training manifest | 97,179 unique SH pairs, 97,695 exposures | All start at 4 kHz. LP has 97,410 unique pairs, including 9,762 at the 15 kHz passband edge. |
| Corrective main | 450 SH out of 2,000 | All start at 4 kHz. Five of 450 LP examples use 15 kHz. |
| Corrective supplement | 40 SH out of 100 | All start at 4 kHz. The 20 Bad and 20 Excellent SH proxy targets extend the probability range to approximately 0.033–0.938. |

The SH operator zeros independently sampled blocks, 500 Hz wide and four frames long, on a 2,048-point Hann STFT with a 512-sample hop. Probability is per band and time block, independent of reference energy. The inverse transform overlaps adjacent windows, so a selected region can retain energy in the reconstructed waveform. No SH+LP recipe occurs in these releases. The separate V2 targeted-audio manifest contains gain, alternative LP, and QN only. Sources: `production/phase1_real_speech_music_v2/manifests/`, `production/phase1_real_speech_music_v2_curated_half_v1/mixed_dev_v1/`, `production/phase1_corrective_captions_v1/release/`, and `LMushra/src/deepmushra_data/{degradations,stft}.py`. Counts for training use stable pair IDs in the sampled manifest. The 44.1 kHz DAC path in the locally available training branch preserves the input rate (`c5cb478:scripts/dac_plugin.py`). Sensitivity of a trained model at 16 kHz is a separate question.

**Audio and captions.** The full V2 base SH metadata puts median 0–4 kHz change at −0.000012 dB. I independently measured the saved reference and processed WAVs for every corrective SH (490) and LP (470). For SH the median changes were −0.00034 dB at 1–4 kHz, −1.97 dB at 12–15 kHz and −2.00 dB at 17–20 kHz. Zero of the 429 SH pairs with usable reference top-band energy met the steep upper-tail test below. The five actual 15 kHz LP controls had a median −98.28 dB change at 17–20 kHz, with median −0.01 dB at 12–15 kHz. For lower LP cutoffs both bands can be in the stopband, so this particular test should only be used to screen for a *high* cutoff.

The corrective SH evidence reports a median 12.31 dB more attenuation in selected regions than in nearby retained regions across all 490. An actual corrective main description (pair `9b7434c614aa71fa117abfc8`) reads “Some upper parts are thinned or missing, while nearby detail in the same range remains present.” Its selected and neighboring energy changes were −15.14 and −0.80 dB. The prior V2 caption-only screen found 36,156 of 97,179 SH descriptions read as upper-frequency loss alone. This is an automated text assessment. The corrective set now provides evidence for selective loss, but cannot demonstrate that the same cue can occur in the mids or under an independent bandwidth limit. [Previous caption screen](../lp_sh_training_screen_20261207/REPORT.md)

## External observation on the released ODAQ signals

The papers define SH through zeroing bands with a controlled probability. The original uses mid/side stereo processing. The stereo extension includes left/right and mid/side processing and a mixed *presentation* condition. SHmix is a listening-test context for LR/MS examples and does not document a cascade of SH and LP. Neither method section specifies a mandatory 16 kHz low-pass. [Original ODAQ §3.2 and Table 1](https://arxiv.org/html/2401.00197v1) · [Stereo extension §§2.2–2.4](https://arxiv.org/html/2512.14259v1) · [Official release](https://doi.org/10.5281/zenodo.23425817)

I paired every named SH stimulus with its released reference on KNN. Native 48 kHz stereo, Hann Welch spectra, 4,096 samples, 50% overlap; sum channel powers before forming ratios. For each band compute (10 log10(P_processed/P_reference)). Compare 17–20 kHz against 12–15 kHz to control for level. All 66 main appearances have reference tail power at least −60 dB relative to total. Appearances across presentations and quality levels repeat source content.

| Main listening-test condition | SH occurrences | ≥20 dB additional tail attenuation | Median additional change (dB) |
|---|---:|---:|---:|
| Original SH | 20 | 5 | −15.26 |
| Stereo SHLR | 20 | 5 | −15.36 |
| Stereo SHMS | 10 | 0 | −9.16 |
| Stereo SHmix | 16 | 4 | −16.81 |
| All main occurrences | 66 | 14 | −16.58 |

Every main occurrence had more loss in the higher band, but the difference ranged from 1.31 to 46.31 dB. Only five had a sustained 20 dB crossing near 16 kHz under the predeclared 14.5–17.5 kHz crossing criterion. All five were the same original choral source at different settings. With the stricter −50 dB reference-energy floor, 9/61 show ≥20 dB additional tail loss. Including supplementary and demonstration folders gives 94 file occurrences (80 distinct decoded float32 reference/target pairs), with 19/94 meeting the tail test. The cutoff test is descriptive: gradual filters, codec-introduced energy, uncorrelated components, and source spectra can change the result.

Two original 10%-probability examples illustrate the difference. The choral recording lost **46.17 dB** at 17–20 kHz versus **0.14 dB** at 12–15 kHz. The glockenspiel lost **1.60 dB** versus **0.24 dB**; half-kHz bands show increases as well as losses. At 1–4 kHz, all four original items changed from approximately −0.20 to −0.40 dB at 10% holes to −3.14 to −4.20 dB at 70%. That is evidence for a level-dependent midband change, not a reconstruction of the actual mask/start frequency.

An exploratory linear-transfer check aligned by cross-correlation (all main lags zero), then estimated reference-coherent output power per channel via |Sxy|²/Sxx. This differs from total output power and is sensitive to decorrelation, nonstationarity and a finite-sample coherence floor. 23/66 main files had ≥20 dB extra coherent attenuation in the tail; still only 5/20 for original SH. Neither test identifies a particular operator chain inside the codec. No listener scores, model errors, or benchmark-derived fit entered the pilot. Because the proposed augmentation was motivated by inspection of this benchmark, describe subsequent ODAQ results as benchmark-informed design; retain an untouched independent test for stronger generalization claims.

**KNN evidence:** `/data/tingyup2/projects/AudioLM/audit_notes/odaq_sh_bandwidth_20261208/` contains `measure.py`, `measurements.json`, `summary.json`, `coherent.py`, `coherent_measurements.json`, `plot.py` and `original_sh_profiles.png`. No external waveform belongs to the synthetic experiment.

## Matched experiment using our own training references

49 ten-second, 44.1 kHz mono training clips from 40 source groups. Eight clips each from EARS, GuitarSet, HiFiTTS-clean, MAESTRO, VCTK and VocalSet, and one available AISHELL-3 clip after reference exclusions. All clips are outside the corrective release; 30 share a source group with it. There is zero reference or source-group overlap with the 960-row mixed validation split. This is an acoustic feasibility sample, not an independent model test or deployment-weighted survey. Of the 49 references, 37 met the −60 dB upper-band energy floor; the median reference tail share varied from −35.3 dB (VCTK) to −69.9 dB (MAESTRO).

Compared identity, LP alone, SH alone, and LP followed by SH. LP used the production causal Butterworth, passband edge 15 or 16 kHz, 1.5 kHz transition, 0.5 dB passband loss and 60 dB stopband attenuation. The upper-band SH mask was the same across start frequencies and both LP settings, and masks were nested by probability. Verified the 1 kHz mask and rendered waveform against the production SH function for every reference at 30%, as well as unmodified STFT reconstruction. In total, 1,029 reference/condition comparisons, including **588 mixtures**; processing in memory, zero new training WAVs. These are repeated conditions on 49 clips.

| Hole probability | Median 1–4 kHz energy change, 4 kHz start | Median 1–4 kHz energy change, 1 kHz start | Median extra attenuation in selected vs adjacent cells below 14 kHz, mixed, 1 kHz start |
|---|---:|---:|---:|
| 10% | −0.00004 dB | −0.54 dB | 9.55 dB |
| 30% | −0.00018 dB | −1.81 dB | 10.49 dB |
| 70% | −0.00060 dB | −5.86 dB | 13.26 dB |

At 30%, pure SH from 1 kHz yielded a median 1–4 kHz drop in every represented corpus (−1.23 to −2.21 dB across corpus medians). The additional local detail survives the LP stage. At 70%, a 5.86 dB loss across a speech- and music-bearing band is a substantial change in the signal. Transferring V2's single-parameter score mapping would silently treat two different acoustic transformations as equivalent.

For each mixed output M, compute the squared difference between STFT magnitudes of M and the same-reference LP-only waveform (contribution of adding SH), and between M and the SH-only waveform (contribution of adding LP). Normalize each by total reference spectral power and compare their ratio in dB. Magnitudes reduce the sensitivity of raw waveform residuals to phase rotation from the causal LP; timing effects can still contribute. The comparison is unweighted and gives large-energy bands more influence. Order and interactions matter. It measures signal differences, not listener salience.

| Start frequency | SH contribution > LP by 3 dB | Within ±3 dB | LP contribution > SH by 3 dB |
|---|---:|---:|---:|
| 1 kHz | 294 | 0 | 0 |
| 4 kHz | 264 | 21 | 9 |

The 4 kHz / 10% setting accounted for 7 of the 9 LP-larger cases. Even when SH has the larger measured contribution, that alone cannot tell us which effect a listener would name first.

![Band energy and the relative contributions of both operators](training_signal_results.png)

## Recommended next experiment

1. Keep the current corrective release as the baseline. Compare enriched pure SH (both start frequencies) and a separate LP-background condition at equal training steps, source coverage, and identity exposure. Cross the start and LP factors independently. Match or stratify by measured distortion and reference bandwidth so the network cannot succeed merely by associating “bigger midrange loss” with SH. Keep 4 kHz weak SH and 15–16 kHz LP-only examples. Include no-change on both full-band and filtered references.
2. For a single SH label, compare **LP(x)** as reference with **SH(LP(x))** as processed. Their common bandwidth makes the differential label defensible. Compare **x** with **LP(x)** for LP controls and **x** with **SH(x)** for ordinary SH. Group all variants of the original recording in one partition. A filtered reference needs explicit provenance as a controlled comparison input.
3. For **x** versus **SH(LP(x))**, both operators are known. Keep their order and parameters, mask, active-band and retained-neighbor measurements, both leave-one-out distances and reference high-band energy in the sidecar. Keep `applied_artifacts=[LP, SH]` and `perceptual_dominance=null`. If a question explicitly asks for holes in the presence of a nuisance filter, SH is a task target. If it asks for all differences, allow both; if it asks for the most audible difference, these data supply no verified answer. Avoid inserting such cases as unconditional SH positives. For ordinary prose, where both changes are supported, a possible description is “The very top is softer, and lower down some detail drops away while other detail in the same range still comes through.” Compute temporal evidence before saying the loss moves or comes back.
4. For changed SH support or a two-operator chain, leave `estimated_quality_mean`, rubric score target, and perceived severity unset unless independently supported. The earlier tails-v1 extrapolation varied probability under the original 4 kHz recipe. It cannot validate these new configurations. Use a classification/caption-only view or mask the score loss; the published fixed-shape rubric requires a numeric score. Keep benchmark data outside every such view.
5. Test benefit on reserved in-house recording groups with same-reference arms. Compare baseline, broadened SH only, LP background only, and both under equal sample/step budgets. Report SH recall, SH→LP confusion, false SH on LP-only/identity, and caption-only identification of selective loss among retained detail. Break these out by start, probability, corpus and reference tail-energy support; summarize uncertainty at source-group level. A useful result improves selective-loss recall on held-out backgrounds without a material rise in false SH on LP-only controls. Have the team set its acceptance margin before viewing predictions. No model was run or trained in this investigation.

## Reproduction

On NNN, source `/scratch/tingyup2/projects/AudioLM/env.sh`, then:

```bash
cd /scratch/tingyup2/projects/AudioLM/experiments/captions/sh_lp_factorial_20261208
export PYTHONPATH=/scratch/tingyup2/projects/AudioLM/LMushra/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/scratch/tingyup2/projects/AudioLM/cache/matplotlib
python inventory.py
python factorial.py
python curated_waveforms.py
python summarize.py
python verify.py
```

Inputs and selections are listed in `references.json`. Counts and quantiles are in `inventory.json`; per-pair saved-WAV measurements in `curated_waveforms.json`; condition measurements in `factorial.csv`; aggregate results in `signal_summary.json` and `split_check.json`. The NNN generator checkout inspected was at `e3b50a6`. For the separate external audit, source KNN's AudioLM environment, change to the KNN evidence directory and run `python measure.py`, `python coherent.py`, and `python plot.py`. The fixed protocol preceded inspection of the spectral results; the aligned transfer analysis was exploratory.
