# Proposed LP/SH caption pilot instructions

This is an experimental policy for the 250 training pairs listed in `pilot_ids.jsonl`. The published generator and captions retain their existing versions.

## Evidence supplied to the writer

Build a small evidence card from the aligned reference and processed signal. Compare regions where the reference has measurable energy. Carry missing measurements as unknown. Keep exact measurements, pair identifiers, class labels, and proxy scores in the research sidecar. Give the writer only verified, plain-language facts about this pair.

| What to establish | Example fact to pass when supported |
|---|---|
| LP passband and stopband have active content and the measurements show broad attenuation above the transition | Lower detail is largely preserved. The upper end is reduced broadly. |
| SH selected regions lose more energy than comparable nearby, unselected active regions in the reconstructed signal | Some of the upper detail is reduced while detail nearby remains. |
| The same active frequency region is selectively attenuated in some frames and relatively preserved in others | The thinning changes over the course of the clip. |
| Reference has little relevant energy, or evidence supports only aggregate treble loss | Only the shared observation is supported. Distinctive evidence is unavailable. |

Activity thresholds and reliable contrasts need to be versioned and tested on independent training clips. A time-varying operator mask alone cannot support an audible interruption. Recovery in the caption requires an observed return after a reduction in a reference-active region. The writer should receive a specific instrument or event only if independently grounded and localized.

## Proposed writer instruction

> Describe how the processed clip differs from the reference in one or two short sentences, using everyday listening language. Tell the reader what changes and, when the evidence supports it, what stays. Use the verified facts provided here. Match the scope of each observation. Use timing language only when the card verifies that pattern. Keep track names, processing terminology, ratings, severity and claims about a listener’s experience out of the description. If the card supports only a general change, return that observation and mark the distinctive cue as insufficient in a separate status field.

For regeneration, supply the new evidence card without the old ambiguous caption. Preserve the original and all decisions separately. For minimal editing, supply the old caption with the card and retain its supported natural clauses. Keep internal decisions out of the model input and target description.

## Proposed acceptance rule for every route

1. Read the candidate text without the artifact label, evidence card, or audio path. Identify its claim as broad upper roll-off, selective loss among retained upper detail, shared/ambiguous, or other. Cite the clause that supports the choice. Include negations in the interpretation.
2. Independently test the scope, direction and timing of that claim against the pair evidence. Check whether the text sounds like an ordinary comparison. Retain the reasoning and outcome in the QA sidecar.
3. Keep grounded and distinctive captions. Route generic captions to minimal editing or regeneration when there is distinctive evidence. Keep genuinely ambiguous examples available for acoustic and score tasks. Mark them as ineligible for *artifact-distinguishing caption* supervision when there is insufficient evidence. Apply this rule after keep, recover, edit, and regenerate operations.
4. Evaluate using randomized original/revised texts and LP/SH comparisons on the same reference. Report grounded contrast, ambiguity/abstention, unsupported claims, technical vocabulary and exact shared sentences separately. A model trained to recognize a signature phrase is a poor proxy for caption quality.

## Controls for the reviewer

| Caption fragment | Expected treatment |
|---|---|
| “The processed version sounds less bright.” | Shared observation. Request a distinctive clause only if supported. |
| “Some of the brighter detail thins out, while the rest still comes through.” | Selective loss. Verify the selected-versus-retained contrast. |
| “The bright edge is softer; the lower notes sound much the same.” | Candidate broad loss. Verify scope and preserved lower content. |
| “The whole recording cuts out.” | Requires broadband interruptions. A pattern confined to upper regions cannot establish this. |
| “There are no gaps.” | A mention of the word *gaps* supplies no positive evidence of selective loss. |
| “It is obvious when the cymbal disappears.” | Requires independently established content and listening evidence. Reject unsupported claims. |

Examples illustrate the policy and are not listener observations or a library of target templates.
