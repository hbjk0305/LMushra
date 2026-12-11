# Evidence and population audit

The authoritative inputs were `/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v1/manifests/checkpoint_1000000` and `/scratch/tingyup2/projects/AudioLM/annotations/caption-poc-fast-v3/run/snapshots/population_1000000/calibrated_llm`. Their release rows were read independently. The processed locator identifies the stable pair ID. The reference hash, ordered WAV paths, original checkpoint, split, nested canonical metadata hash and teacher-output ID bind caption rows to that pair. The SQLite primary keys reject duplicates. Every accepted ID joins to its original two-input row. All 999,773 issued captions join to one accepted ID. The caption ledger confirms the remaining 218 training and 9 validation IDs were rejected. Those teacher outputs stay excluded. Scaffold text for eligible missing captions comes from the pre-existing technical template.

| Split | LP | SH | UN | QN | Identities |
| --- | --- | --- | --- | --- | --- |
| train | 241,310 | 241,320 | 241,045 | 241,290 | 0 |
| valid | 8,690 | 8,680 | 8,955 | 8,710 | 0 |

The 1M physical triplet records reference 29,514 distinct saved reference digests, 13,008 parent-file digests and 1,097 source groups. Degraded digests are unique in the checkpoint. Zero accepted records have equal reference/processed hashes, identical locators or relative residual energy below 1e-12. This census uses recorded write-time evidence. The independent V2 check reread 64 existing triplets, eight per family and split. Rehashing every WAV would add substantial I/O.

## How identities entered supervision

The production configuration schedules four artifact families, with a target of 250,000 each. `LMushra/scripts/production_run.py` rejects no-effect/missing-quality records and relative-energy values below 1e-12 before publication. The rejection ledger counted {'checkpoint_or_final_quota_excess': 21, 'near_identical_objective_threshold': 331, 'no_effect_quality_not_estimated': 45638}. These exclusions were processing attempts. None became an intentional identity. The downstream calibrated export began with this identity-free accepted population. Its rejections and caption deduplication cannot explain the original absence.

| Historical training manifest | LP | SH | UN | QN | none | Total |
|---|---:|---:|---:|---:|---:|---:|
| LoRA | 72418 | 72481 | 72491 | 72040 | 85 | 289515 |
| projection | 168743 | 168775 | 168549 | 169250 | 216 | 675533 |

Every historical changed training ID matched its V1 reference and family. Every original projection/LoRA identity reused a V1 reference in both input slots. The 85 LoRA identities cover 85 parent recordings and 70 groups. They use the literal target severity `none`. The historical two-stage adapter script selects fields and input roles. The upstream creator's rationale for the number of extra identities was unavailable. The severity preprocessing directory under the teammate's account was access-restricted. The manifests establish exposure opportunity, and the archived runs report one epoch. Per-rank optimizer sampling histories were not replayed. The imbalance alone does not establish why a trained model calls identity UN.

## Research evidence

The Stage 1 reports document overlap among prior research panels and the 222/240 scalar-energy result. Stage 2A showed energy-controlled matching and identity errors on development audio. Stage 2B preserved strong early acoustic discrimination for weak UN versus gain and weak final-prompt discrimination. The independent speaker and team160 reports motivate source/operator controls. The reports were read for protocol design. V2 construction used source reservations and V1 measurements. It used no benchmark responses, ODAQ scores, locked DAPS signals or development mistake lists. Input hashes, historical manifests and the exact research reports are listed in `configs/input_lock.json`. No model was trained.
