# Additional audio and processing costs

| Split | Gain-change | Alternative LP | Matched QN |
| --- | --- | --- | --- |
| train | 80 | 16 | 0 |
| valid | 12 | 8 | 8 |

Every new pair reuses an eligible saved reference and writes processed and residual DOUBLE WAVs. The pilot produced 124 logical pairs and 248 new WAVs, totaling 874,963,840 bytes. Three disposable smoke fixtures took 0.187 s. The retained pilot took 4.71 s wall and 4.66 CPU s, including readback. No GPU or LLM was used. Full archive indexing took 147.5 s and the original caption scan 297.1 s; the subsequent grounding pass took 53.7 s. These are stage timings, not total CPU billing. A fresh reproduction records each stage with GNU time.

Gain uses g = 1 − sqrt(E_UN), selecting a weak nominal UN when available on the same reference. Gain is strictly positive and below unity. Subtraction against the exact saved reference gives the residual. Float32 loader checks retain the difference. A subsequent consumer that independently normalizes both clips could erase it. Gain has its own control label and no assigned quality.

The independent LP operator is a causal minimum-phase FIR derived from a 255-tap Kaiser-windowed prototype with unit DC gain and design cutoffs at 8, 11.5 or 15 kHz. Coefficient hashes, uncompensated phase and measured stopband response are recorded. Its cutoff convention differs from the original Butterworth passband edge. The eight additional QNs reuse the validated local additive-noise operator at SNR = −10 log10(E_UN) to support validation energy coverage. They have no transferred calibration value. No training UN/LP pairing was manufactured or acceptance threshold loosened.

Every retained render was read back at 44.1 kHz mono for 441,000 samples, checked for clipping, numerical identity and exact residual equality. The reference and processed audio preserved gain and alignment. The stereo/downmix proposal was deferred. PE and TM are held out; phase and STFT support in permitted operators may still produce overlapping acoustic characteristics.
