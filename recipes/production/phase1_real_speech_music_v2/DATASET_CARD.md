# DeepMUSHRA synthetic dataset V2

**Use.** Compare a 10-second, 44.1 kHz mono recorded reference with its processed counterpart. The input order is reference first. Residuals are diagnostic sidecars. All V1 roles retain their original absolute destinations on NNN.

| Resource | Train | Validation |
|---|---:|---:|
| Eligible V1 changed pairs | 872,175 | 709 |
| Virtual exact identities | 25,872 | 20 |
| Standard caption or classification examples | 898,047 | 729 |
| Rendered diagnostic pairs | 96 | 28 |
| Main ABX trials | 12,000 | 240 |
| Additional exact-energy ABX controls | 160 | 40 |
| Relative-quality pairs | 985 | 38 |

Seven source corpora contribute to the frozen audio. V2 validation is piano-only. Processing labels and digital identity are known. The quality proxy transfers an existing stereo reference-domain mapping onto approximate synthetic mono operators. Its bands omit synthetic transfer uncertainty. No additional ratings were used and there are no human severity or ABX labels. Preserve the source-specific licenses and recording provenance in original metadata before sharing examples. [Source audit](reports/V2_SOURCE_SPLIT_AUDIT.md) · [Comparison](reports/V2_DISTRIBUTION_COMPARISON.md) · [Limitations](reports/V2_LIMITATIONS.md)
