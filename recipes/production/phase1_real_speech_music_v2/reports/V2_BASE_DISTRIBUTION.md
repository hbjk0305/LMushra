# Base population and eligibility

| Split | LP | SH | UN | QN | Identities |
| --- | --- | --- | --- | --- | --- |
| train | 241,310 | 241,320 | 241,045 | 241,290 | 0 |
| valid | 8,690 | 8,680 | 8,955 | 8,710 | 0 |

All four families have 250,000 accepted examples. Source content is uneven. Film, commercial music mixtures and conversational ensembles are outside this release.

| Corpus | Accepted examples |
| --- | --- |
| AISHELL-3 | 1,859 |
| EARS | 417,495 |
| GuitarSet | 36,472 |
| HiFiTTS-clean | 105,200 |
| MAESTRO-v3 | 424,608 |
| VCTK-0.92 | 5,247 |
| VocalSet-ordinary | 9,119 |

| Family | Low proxy | High proxy | Min relative energy | Max relative energy |
| --- | --- | --- | --- | --- |
| LP | 22.778 | 97.948 | 4.883e-05 | 3.814 |
| QN | 20.055 | 92.656 | 0.00478 | 0.5986 |
| SH | 25.206 | 78.782 | 1.296e-07 | 0.3578 |
| UN | 45.806 | 89.952 | 1.014e-12 | 0.3533 |

V2 eligibility preserves the assigned split of every retained row.

| Split | LP | SH | UN | QN | Virtual identities |
| --- | --- | --- | --- | --- | --- |
| train | 217,650 | 217,670 | 219,215 | 217,640 | 25,872 |
| valid | 180 | 180 | 169 | 180 | 20 |

The machine census in `audit/distribution.json` crosses split, eligibility, corpus, domain, family, implementation, nominal Q1–Q5 or continuous setting, and 20-point quality-proxy bin. `audit/sampling_train_4000.json` records the same pilot exposure dimensions and the number of unique available pairs. Production human severity is null throughout.
