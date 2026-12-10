# V1 and V2 comparison

| Property | V1 | V2 |
| --- | --- | --- |
| Existing audio reused | 1,000,000 accepted triplets | All 1,000,000 indexed; 872,884 eligible changed pairs |
| Newly rendered audio | 1,000,000 accepted original triplets | 124 additional pairs; 248 additional WAVs |
| Unique reference clips | 29,514 | 29,514 indexed; 25,892 eligible |
| Unique source groups | 1,097 | 1,097 indexed; 919 eligible |
| Intentional identity examples | 0 | 25,892 virtual pairs |
| LP/SH/UN/QN distribution | 250,000 each | See eligible counts below; 24 LP and 8 QN additional diagnostics |
| Effective identity training exposure | 0% in production; 85/289,515 in historical LoRA | 0%, 5%, 10%, 20% configured; one pass of full SFT includes one per eligible clip |
| Counterfactual groups | No published grouped view | 25,892 indexed groups |
| Gain-only controls | 0 labeled | 92 |
| Energy-matched artifact controls | No released checkpoint match list | 12,511 strict same-reference pairs, plus 8 rendered QN controls |
| ABX trial families | No checkpoint ABX view; separate historical diagnostics | 7 main tasks plus extended T6 controls |
| Alternative operators | Canonical family operators | 1 new minimum-phase FIR LP operator |
| Captions reused | 999,773 original accepted pseudo-captions | 431,396 eligible changed rows reuse original wording |
| Captions repaired | No V2 checks applied | 0 |
| Captions flagged | 832,556 teacher warnings | 503,925 across the accepted caption population |
| Storage cost | 12,536,032,374,784 bytes (archived production measurement incl. downloads) | 10,101,876,119 logical bytes in audio, manifests, views and audit; 874,963,840 in new audio |
| Rendering cost | Historical total CPU charge unmeasured | 4.71 s wall / 4.66 s CPU for retained pilot |

| Split | LP | SH | UN | QN | Virtual identities |
| --- | --- | --- | --- | --- | --- |
| train | 217,650 | 217,670 | 219,215 | 217,640 | 25,872 |
| valid | 180 | 180 | 169 | 180 | 20 |

**Counting units.** The base index reuses 2,104,195 distinct WAV locators including 1M residual sidecars and 104,195 reference locators. Several reference locators share one of 29,514 saved digests. Physical inode counts were not remeasured. The two-waveform input has 1,104,195 distinct V1 locators. The V2 union contains 1,026,016 logical pairs across eligible and excluded sources. The eligible extended universe has 898,900. The standard SFT contains 898,047 training and 729 validation rows. Gain, alternative LP and extra QN stay in separate diagnostic views.

| Pilot | none | LP | SH | UN | QN | Distinct groups | Max exposures per group |
| --- | --- | --- | --- | --- | --- | --- | --- |
| identity_05 | 200 | 950 | 950 | 950 | 950 | 917 | 9 |
| identity_05_original_artifacts | 200 | 948 | 949 | 955 | 948 | 917 | 9 |
| identity_10 | 400 | 900 | 900 | 900 | 900 | 916 | 5 |
| identity_10_original_artifacts | 400 | 898 | 899 | 905 | 898 | 916 | 5 |
| identity_20 | 800 | 800 | 800 | 800 | 800 | 916 | 5 |
| identity_20_original_artifacts | 800 | 799 | 799 | 804 | 798 | 916 | 5 |
| original_distribution | 0 | 998 | 998 | 1006 | 998 | 917 | 8 |

Classifier targets and ranking trials reference these same audio assets. Each main training ABX trial is a comparison across three pairs. A trial count, caption count or repeated sampler exposure does not increase recorded hours. Residual energy is sufficient for exact digital identity in T5 by design. T2, T4 and T6 are the relevant controls for operator matching beyond energy.
