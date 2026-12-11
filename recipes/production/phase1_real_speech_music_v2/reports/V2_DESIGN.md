# V2 design and sampling

The V2 root is a sibling of the frozen production release. `manifests/base_audio_index.jsonl` retains every accepted V1 record with stable IDs and original paths. Each row points by byte offset into the respective frozen checkpoint metadata for masks, seed, source provenance and all processing details. The base index itself retains parameters, configuration fingerprints, measurements and the transferred quality estimate. No raw shard concatenation was used. Records with an exclusion remain available in this index.

**Identity.** One deterministic pair per eligible saved-reference SHA-256. Both paths resolve to the same existing WAV. The virtual sidecar represents 441,000 exact float64 zeros. No files are needed to represent it.

**Exposure.** Each pilot has 4,000 unique exposures. Family streams use a common seed. The sampler interleaves source corpora and groups, rotates the available domain/operator/level/quality-bin strata within a group, and exhausts a class before replacement. When requested exposures exceed class supply, its stream begins another seeded pass. This is a group-aware experimental design. The original-distribution control preserves eligible artifact proportions while using the same group policy. A direct sequential view of natural accepted rows is available in the base index. At an epoch of 1,000,000 draws with 20% identities, each eligible training identity would be used an average of 7.73 times. No WAV duplication is involved.

| Pilot | none | LP | SH | UN | QN | Distinct groups | Max exposures per group |
| --- | --- | --- | --- | --- | --- | --- | --- |
| identity_05 | 200 | 950 | 950 | 950 | 950 | 917 | 9 |
| identity_05_original_artifacts | 200 | 948 | 949 | 955 | 948 | 917 | 9 |
| identity_10 | 400 | 900 | 900 | 900 | 900 | 916 | 5 |
| identity_10_original_artifacts | 400 | 898 | 899 | 905 | 898 | 916 | 5 |
| identity_20 | 800 | 800 | 800 | 800 | 800 | 916 | 5 |
| identity_20_original_artifacts | 800 | 799 | 799 | 804 | 798 | 916 | 5 |
| original_distribution | 0 | 998 | 998 | 1006 | 998 | 917 | 8 |

**Counterfactuals.** Groups use saved reference hashes. Weak and stronger denote the lowest and highest quartiles of the supported parameter axis, after orienting SH probability upward and LP cutoff, UN crossover and QN SNR downward for increasing nominal strength. The middle half remains available. The exact Q knot or continuous parameter is retained independently. Each variant records its energy, mask/change ratios, quality prior and original index offset. Missing slots are explicit. `counterfactual_extensions.jsonl` adds new controls by the same group ID. Each eligible reference supplies a virtual identity.

The full SFT file lists accepted changed rows and then virtual identities. Use the pre-shuffled matched pilots or enable training-time shuffling for full-epoch studies.

**Input boundary.** Supervision keys, residuals, masks, operator names, quality proxies, row IDs and paths are excluded from the text prompt. The Swift media resolver consumes two file locators and supplies ordered waveform features. `scripts/pair_inputs.py` gives classification and ABX consumers only the waveform arrays for each role and rejects out-of-partition keys. Forwarding raw filename strings to an encoder or a text prompt would violate this contract.

**Target boundary.** The original free-text SFT uses exactly `messages` and `audios`. The separately named structured pilot keeps that envelope and uses the historical three-field JSON response. Digital identities have severity `"none"`. Changed records use JSON null for unverified perceptual severity, consistent with V1 perceptual metadata. Legacy severity scorers that require a positive category will need a masked severity loss or explicit null handling. No proxy is promoted to a human label.
