# Curated V2 captions and mixed speech–music validation

For upcoming caption-training runs, use `mixed_dev_v1/train.balanced.jsonl` and `mixed_dev_v1/valid.caption.jsonl` together on NNN. The 960 development pairs cover all seven source corpora. Earlier project checkpoints may already have seen these groups. Use a base initialization with no prior project training on the reserved sources. Keep ODAQ and locked DAPS in the separate final evaluation protocol.

```bash
root=/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2_curated_half_v1
train="$root/mixed_dev_v1/train.balanced.jsonl"
valid="$root/mixed_dev_v1/valid.caption.jsonl"
# In a training checkout with scripts/train_dac_dummy_100.sh (hwangbo/train):
# bash scripts/train_dac_dummy_100.sh --dataset "$train" --val_dataset "$valid" --max_steps -1 --num_train_epochs 1
```

## Files, counts and actual example rows

Paths in the first two data columns are relative to `$root/mixed_dev_v1/` and `$root/team/`, respectively. Click the row count to open the complete first JSONL record from that specific file. The caption and ID examples retain the two absolute audio paths or the exact pair ID as stored. The full metadata examples include nested measurements, calibration and review history.

| Filename | Upcoming runs · mixed split | Frozen team release · prior runs | Use |
|---|---:|---:|---|
| `metadata.jsonl` | [414,369](examples/mixed_dev_v1/metadata.jsonl) | [1,026,016](examples/curated_v2/metadata.jsonl) | Mixed split contains every unique pair in its train and validation files. The frozen master covers the entire production population, virtual identities and diagnostics, including unselected pairs. |
| `train.caption.jsonl` | [413,409](examples/mixed_dev_v1/train.caption.jsonl) | [449,016](examples/curated_v2/train.caption.jsonl) | One loader row per unique training pair. The old frozen name was `train.unique.jsonl`. |
| `train.metadata.jsonl` | [413,409](examples/mixed_dev_v1/train.metadata.jsonl) | [449,016](examples/curated_v2/train.metadata.jsonl) | Full training metadata, in unique caption order. |
| **`train.balanced.jsonl`** | [434,200](examples/mixed_dev_v1/train.balanced.jsonl) | [470,160](examples/curated_v2/train.balanced.jsonl) | Training exposures in a deterministic shuffled order. The original release called its first such order `train.epoch0.jsonl`. |
| `train.balanced.ids.jsonl` | [434,200](examples/mixed_dev_v1/train.balanced.ids.jsonl) | [470,160](examples/curated_v2/train.balanced.ids.jsonl) | Pair ID in balanced exposure order. Use this file to join a repeated caption example back to metadata. |
| **`valid.caption.jsonl`** | [960](examples/mixed_dev_v1/valid.caption.jsonl) | [729](examples/curated_v2/valid.caption.jsonl) | Source-grouped development captions. Use the mixed split for new runs and the frozen split for reproducing historical runs. |
| `valid.metadata.jsonl` | [960](examples/mixed_dev_v1/valid.metadata.jsonl) | [729](examples/curated_v2/valid.metadata.jsonl) | Complete development records in the same order as the corresponding captions. |

The first mixed validation row is VocalSet QN, pair `96a47bed41439acffc6f9d59`. Its strength came from a continuous parameter draw and its estimated quality is 34.0943/100. Its caption reads “The processed audio has a perceptually addition of noise that affects most of the time and frequency regions.” The awkward wording is present in the frozen automatically curated target. Keeping the original examples makes this limitation visible. Text agreement measures agreement with pseudo-labels; the panel has no human caption or audibility labels.

Use `caption_split` for membership in the chosen file and `pair_id` for joins. In the mixed split, `parent_caption_split` and `parent_caption_row` trace the old release. The original `source_split` can therefore still say `train` for a new development row. The model reads only `messages` and the ordered `audios` list (reference, processed). In metadata, `processing_level` is the generator condition, `parameters` gives its physical units and `estimated_quality_mean` gives a provisional mapped score. Digital identity receives 100 by convention. Human MUSHRA scores and measured perceptual severity are unavailable.

```bash
cd "$root/mixed_dev_v1"
head -n 1 valid.caption.jsonl | jq .
head -n 1 valid.metadata.jsonl | jq '{pair_id,corpus,artifact,processing_level,parameters,estimated_quality_mean,perceived_severity}'
```

## Why change validation?

The V1 validation partition had 54 groups. All 54 had appeared in historical diagnostics. The parent V2 filters excluded formal development groups and related identifiers, and removed previously examined recordings and excerpts. The 729 surviving pairs represented only 20 excerpts from two MAESTRO compositions. Simply adding training speech to that file would allow the same speaker or recording to appear on both sides.

For this version we reserve **whole source groups before sampling development pairs** and issue a companion training manifest. Every selected pair came from the previous curated training pool. The seven-corpus panel supports model selection for **new runs using these training exclusions**. The frozen team training file, the million-pair training export, old project adapters, and auxiliary ABX/ranking manifests can all reintroduce held-out sources. Apply the same exclusions to *every* training stage if adding auxiliary tasks. The original 729 development pairs remain available separately for longitudinal comparisons.

## Validation selection

| Corpus | Content | Groups | Parent recordings | Reference clips | Pairs | Identity | Each of LP, SH, UN, QN |
|---|---|---:|---:|---:|---:|---:|---:|
| AISHELL-3 | Mandarin speech | 8 | 15 | 15 | 80 | 8 | 18 |
| EARS | Expressive speech | 8 | 200 | 200 | 200 | 20 | 45 |
| HiFiTTS-clean | Read English speech | 1 | 80 | 80 | 80 | 8 | 18 |
| VCTK | Multi-speaker English speech | 12 | 15 | 15 | 120 | 12 | 27 |
| GuitarSet | Performed guitar | 1 | 12 | 24 | 160 | 16 | 36 |
| MAESTRO | Acoustic piano | 16 | 16 | 83 | 160 | 16 | 36 |
| VocalSet | Singing | 4 | 33 | 43 | 160 | 16 | 36 |
| **Total** | **480 speech, 480 music** | **50** | **371** | **460** | **960** | **96** | **216** |

These quotas make both domains count equally and give guitar, piano and singing equal representation. EARS supplies more independent speech recordings than AISHELL-3 or VCTK in the available ten-second pool. Each corpus has the same 10% identity and 22.5% per artifact. These are chosen experimental weights. Each artifact covers Q1–Q5 and has 107 continuously sampled conditions out of 216. The six nominal conditions do not establish six levels of perceived severity.

Selection uses seed `20261203`, locked before model scoring. Within each corpus it ranks eligible groups deterministically, prioritizing groups absent from the named historical training provenance files. It cycles through groups and spreads choices over references, recordings and parameter settings. Guitar validation reserves one performer and three or more charts, with matching charts excluded from training. Other checked aliases include composition, opus, catalog number, book and song where recorded. MAESTRO event year is contextual; the parent eligibility protocol already excludes its reserved formal-development year.

The original 449,016 unique curated training pairs divide into 413,409 for new training, 960 for new development and 34,647 withheld alongside the reserved sources or aliases. The resulting training pool has 852 groups, 11,389 parent recordings and 23,983 references. The balanced manifest keeps all unique training pairs and repeats enough examples to reach **43,420 identity exposures and 97,695 per changed family**. Both splits reuse existing audio and captions. No new waveforms or labels were generated.

| Check across the new train and development files | Result |
|---|---:|
| Shared pair IDs, reference clips, parent recording hashes or source groups | 0 in each category |
| Shared checked work, opus, catalog, book, song or guitar chart aliases | 0 |
| Development groups also present in the named historical training provenance files | 10 of 50 |

Run validation on the entire 960-pair file. Report speech and music separately, the per-corpus and per-artifact metrics, and identity false positives. Use group-level uncertainty estimates where there are enough groups. The single held-out HiFiTTS speaker and single GuitarSet performer are case studies. Several variants can share one reference. The 960 rows therefore do not represent 960 independent recordings. Unknown performer aliases and foundation-model pretraining exposure remain unverified. The locked external evaluations retain their own purpose.

## Verification and reproduction

On NNN, `mixed_dev_v1/selection.json` gives every reserved group and alias, class counts and source overlap checks. `SHA256SUMS` covers the emitted files. From a `pt/data` checkout, these commands verify the release and rebuild in a separate directory from its frozen inputs.

```bash
(cd "$root/mixed_dev_v1" && sha256sum --check SHA256SUMS)
project=/scratch/tingyup2/projects/AudioLM
"$project/envs/production-py310/bin/python" scripts/verify_curated_mixed_dev.py "$root/mixed_dev_v1"
python3 scripts/build_curated_mixed_dev.py --project "$project" --output "$root/mixed_dev_v1_replay"
```

An independent pass verified all 414,369 caption/metadata matches and all 434,200 training exposures against their pair IDs. It decoded and checksum-checked all 1,615 distinct development WAV paths (10 seconds, 44.1 kHz mono, finite samples). No known reference or processed-file digest crossed splits. The archived ms-swift / DAC loader and collator passed a 40-row CPU smoke test covering all 35 corpus-by-class validation cells plus five balanced training rows. All eight release checksums passed.

The frozen per-reference eligibility decisions are at `$project/production/phase1_real_speech_music_v2/manifests/source_eligibility.jsonl`. The original exclusions and historical exposure are documented in its sibling `reports/V2_SOURCE_SPLIT_AUDIT.md`. The published selection counts are also available in this repository. [Machine-readable split report](examples/mixed_dev_v1/selection.json)
