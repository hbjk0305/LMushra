# Full V2 caption curation

On NNN, run `python3 code/status.py` from this directory for the current state. Only `release/SHA256SUMS` indicates that publication and loader validation have completed. An intermediate SQLite row, approved caption, or planned exposure is not a published training example.

## Inputs and decisions

The parent is the eligible full V2 caption training export. Membership was verified against both reference and processed paths; metadata and prior caption text were joined by stable pair ID or by a validated file offset and ID. The original V2 source exclusions apply. Training and curation use no evaluation examples. Sampling is proportional by corpus, nominal level and proxy-score bin within each artifact. Recording groups rotate within each cell. Text approval uses surface checks, a target-blind semantic extraction compared with acoustic evidence, and a separate evidence-conditioned review. A recognized concrete change is required. The audio quality score is not a caption score. Declining an example or stopping after reaching a quota is recorded separately from a detected factual defect.

The identity-only layer is `manifests/identity.train.metadata.jsonl`. All 25,872 entries have identical audio paths and a virtual zero residual. Each receives quality 100, loss 0 and explicit convention provenance. The combined unique target is 449,016 pairs, with 105,786 per changed artifact. A balanced epoch has 470,160 exposures. The 10% identity share applies to exposure. The original WAVs are reused in place.

## Quality checks and limitations

The 1,000 full-V2 qualification pairs have 250 examples per family, split evenly between V2 reuse and other caption decisions. Historical failed checks and the final results are in reports/. Probe sentences repeat across different evidence packets; raw judgment counts overstate the independent linguistic diversity. A later challenge uses fresh wording and source IDs. The method is automatic semantic and signal-evidence screening. Its scores do not establish human agreement or improvement after training.

## Reproduction and restart

Use the NNN project environment. Use a separate workspace of the same depth for a fresh build. `code/prepare.py` prepares an index from frozen full-V2 resources. `code/preflight.py` verifies membership arithmetic, strata allocation and epoch rotation. Start `bash code/teacher.sh` on its specified idle H100 before running `code/curate.py`, `code/challenge.py` and `code/blind.py` in order. Use `code/stage.py` to materialize the identity convention and qualification loader fixture. The real loader uses the existing annotation-loader-smoke-v1 environment. `code/writer_test.py` evaluates a narrow writing brief on held-back training candidates. A family with at least 40/64 accepted cases qualifies independently. QN and SH qualified; LP and UN retain the original writer. `bash code/release.sh` runs population selection, export, comparisons, manifest and loader checks, and atomic release. Never run two population controllers against the same build database. An interrupted run resumes completed decisions and inference receipts. `code/deliver.py N` creates subsequent deterministic balanced orders after release, where N is a positive epoch number.

Machine inputs to the student have only messages and two audio paths. After publication use release/train.epoch0.jsonl for balanced training and release/train.metadata.jsonl for one sidecar per unique pair. The epoch IDs join to that sidecar by pair_id. Release text and count verification live under reports/.
