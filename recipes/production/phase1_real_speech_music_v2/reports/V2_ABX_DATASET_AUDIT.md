# ABX and ranking views

Each role refers to one ordered reference–processed pair. A and B share a reference. X comes from another group in the same content domain. Positions are balanced per task. Trial inputs contain only opaque IDs. Answers and design strata live in separate key files. Every trial shares one inherited partition. Canonical candidate-set/query combinations were deduplicated across main families in each split.

| Task | Target rule |
|---|---|
| T1 | Match the processing family across content. |
| T2 | Match family with the entire A/B/X energy span within 2 dB. Half the trials favor the correct candidate by energy. |
| T3 | A/B share one Q knot, X shares the correct family at a different knot. |
| T4 | Match family while the incorrect candidate is at least 3 dB closer to X in energy. |
| T5 | Match digital identity or change. Changed queries may use another changed family. |
| T6 | UN versus QN with the T2 constraints. An indexed train-only same-reference match bank supplies scarce eligible anchors. |
| T6-extension | UN versus gain or additional QN with equal candidate energy by construction. Both answer families appear. |
| T7 | Match within-family transferred quality. Even the worst-case distance to the correct candidate across the three stored bands must beat the best-case distance to the incorrect one by over 2 points. |

The Stage 2A scalar is E = sum((d−r)²) / sum(r²), compared using absolute distances in 10 log10 E. Digital zero is handled exactly. Ties within 1e-7 dB receive half credit. Stored measurements agree with 64 decoded V1 triplets. No fitted baseline or model is involved. T2 and T4 scalar performance follows the design and is not evidence of learned robustness.

## Training

| Task | Trials | Correct A/B | References | Groups | Unique pairs | Energy-only accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | 2000 | 1000/1000 | 1414 | 613 | 5334 | 86.45% |
| T2 | 2000 | 1000/1000 | 1272 | 591 | 4568 | 50.00% |
| T3 | 2000 | 1000/1000 | 1419 | 623 | 4863 | 82.95% |
| T4 | 2000 | 1000/1000 | 1391 | 626 | 5102 | 0.00% |
| T5 | 1500 | 750/750 | 1358 | 548 | 3218 | 100.00% |
| T6 | 1500 | 750/750 | 1779 | 310 | 3194 | 50.00% |
| T7 | 1000 | 500/500 | 1015 | 491 | 2804 | 86.20% |
| T6-extension | 160 | 80/80 | 80 | 80 | 160 | 50.00% |

## Validation

| Task | Trials | Correct A/B | References | Groups | Unique pairs | Energy-only accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | 40 | 20/20 | 19 | 2 | 111 | 87.50% |
| T2 | 40 | 20/20 | 18 | 2 | 95 | 50.00% |
| T3 | 40 | 20/20 | 19 | 2 | 106 | 75.00% |
| T4 | 40 | 20/20 | 19 | 2 | 114 | 0.00% |
| T5 | 40 | 20/20 | 20 | 2 | 76 | 100.00% |
| T7 | 40 | 20/20 | 20 | 2 | 112 | 87.50% |
| T6-extension | 40 | 20/20 | 12 | 2 | 32 | 50.00% |

The main validation T6 UN/QN panel had zero qualifying trials. Eight diagnostic QNs at UN-matched energy support the separate extension. The main training bank searches a seeded group-aware pool of at most 5,000 references plus the full eligible same-reference UN/QN index. The reproducible all-reference option supports larger studies. Validation choices use a fixed construction rule; no evaluation predictions are inspected. V2 development has only two source groups.

Same-reference strict pairs use the closest available combination per contrast per reference. Counts within 2 dB: {'train|QN': 1798, 'train|SH': 10697, 'valid|SH': 16}. Available anchors before the tolerance gate: {'train|LP': 21509, 'train|QN': 21508, 'train|SH': 21511, 'valid|LP': 18, 'valid|QN': 18, 'valid|SH': 18}. UN/LP had zero strict matches. The separate relative-quality manifests contain 985 training and 38 validation comparisons between disjoint conditional bands. These bands describe the original reference domain. There is no validated synthetic transfer interval or human ABX target. Family/domain counts and union coverage appear in `audit/abx_final.json`.
