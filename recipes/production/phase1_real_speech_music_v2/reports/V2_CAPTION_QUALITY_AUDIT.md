# Caption provenance and factual checks

Joined all 999,773 accepted calibrated-teacher rows to V1. Teacher statuses were {'accepted': 53, 'unchecked': 167164, 'warning': 832556}. The teacher's accepted/unchecked/warning status and V2 factual-review status describe separate checks.

| Scope | Reused wording | Clear repairs | Uncertain, flagged |
| --- | --- | --- | --- |
| train | 478286 | 0 | 486461 |
| valid | 17562 | 0 | 17464 |

The checks cover explicit operator or exact-identity contradictions, LP direction, UN tonal contrast, selected time-frequency coverage, listener/audibility language, content attribution, specific locations and severity language. Direction checks compare both logged UN contrast statistics. An explicit TF majority claim is screened against selected coverage and measured magnitude-change coverage with a dead band around one half. UN/SH mentions of high-frequency processing can be supported by the actual crossover/start parameter. Qualified statements and ambiguous acoustic extents remain review flags. The final nonexclusive flag counts are {'extent_or_detection_needs_review': 96324, 'frequency_scope': 98913, 'listening_claim': 382966, 'severity_unverified': 12482, 'source_attribution': 52360, 'specific_extent': 24524, 'specific_sound_or_distortion': 8037, 'tf_fraction_direction': 427}.

No caption met the implemented high-confidence factual-repair rule in this population. This result does not establish a zero semantic error rate. Flagged rows keep the original wording and use their canonical technical description in the conservative SFT view. There were 227 rejected captions. Eligible underlying audio can still use its independent V1 technical target, with explicit provenance. Synthetic human audibility, quality category and perceived severity remain unknown. Calibrated numerical targets are retained separately for proxy ranking.

`manifests/caption_audit_*.jsonl` stores original text, original/sidecar offsets, first-pass flags and selected text. Apply `caption_grounding_delta_*.jsonl` by ID for final evidence and decisions. `audit/index.sqlite.captions` holds the merged decision. All original LLM exports remain intact. A 256-case training-only review pilot in `views/caption_review_pilot/train.jsonl` pairs original and conservative wording with operator evidence. It includes 64 distinct source groups per artifact. Review outcomes are pending. No LLM calls or manual listening labels were added. The lexical checks can miss paraphrases and can flag sound descriptions compatible with the signal. The high fallback rate changes text style; compare against the original caption view before any large LoRA study.

The contrastive pilot has 795 training comparisons over 756 unique pairs and 249 groups. Positive and negative statements contrast known operators or identity, and some probe the logged passband edge. UN/QN and UN/gain examples test both directions. Parameter-decoy cases require operator-level attribution and are not proof that a listener can recover the exact cutoff. Pair-level provenance is in `views/contrastive_caption/train.jsonl`.
