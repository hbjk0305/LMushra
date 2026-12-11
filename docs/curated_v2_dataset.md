# LMUSHRA V2 dataset

On NNN, run this from your training checkout on the [hwangbo/train branch](https://github.com/hbjk0305/LMushra/tree/hwangbo/train).

```bash
root=/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2_curated_half_v1
train="$root/mixed_dev_v1/train.balanced.jsonl"
valid="$root/mixed_dev_v1/valid.caption.jsonl"

bash scripts/train_dac_dummy_100.sh --dataset "$train" --val_dataset "$valid" --max_steps -1 --num_train_epochs 1
```

## Files

Each filename links to one complete example row.

| File | Rows | Description |
|---|---:|---|
| [`metadata.jsonl`](examples/mixed_dev_v1/metadata.jsonl) | 414,369 | Full metadata for every unique training and validation pair. |
| [`train.caption.jsonl`](examples/mixed_dev_v1/train.caption.jsonl) | 413,409 | One caption and two audio paths per unique training pair, reference first. |
| [`train.metadata.jsonl`](examples/mixed_dev_v1/train.metadata.jsonl) | 413,409 | Full training metadata in the same order as `train.caption.jsonl`. |
| [**`train.balanced.jsonl`**](examples/mixed_dev_v1/train.balanced.jsonl) | **434,200** | Shuffled training rows, including repeats. **10% identical pairs** (43,420) and **22.5% each for LP, SH, UN, and QN** (97,695 per artifact). |
| [`train.balanced.ids.jsonl`](examples/mixed_dev_v1/train.balanced.ids.jsonl) | 434,200 | One `pair_id` per balanced training row, in matching order. |
| [**`valid.caption.jsonl`**](examples/mixed_dev_v1/valid.caption.jsonl) | **960** | One caption and two audio paths per held-out validation pair. |
| [`valid.metadata.jsonl`](examples/mixed_dev_v1/valid.metadata.jsonl) | 960 | Full validation metadata in the same order as `valid.caption.jsonl`. |

## Metadata fields

| Field | Meaning |
|---|---|
| `pair_id`, `caption_split` | Stable pair identifier and current split (`train` or `valid`). |
| `artifact` | Bandwidth limitation (`LP`), spectral holes (`SH`), unmasked noise (`UN`), quantization-like noise (`QN`), or exact identity (`none`). |
| `processing_level`, `parameters` | Fixed condition (`Q1`–`Q5`) or sampled setting (`continuous`), plus the physical parameters applied. Exact identities have no processing level. |
| `estimated_quality_mean`, `estimated_quality_category` | Mapped quality estimate on a 0–100 scale and its category when available. Exact identities receive 100 by convention. |
| `perceived_severity`, `human_mushra_score` | Human perceptual labels. Both are unmeasured for these pairs. |
| `description` | Caption text. In the caption files, the same text is in `messages[-1].content`. |

**How the five intervals work.** For each clip and artifact, the generator divides the artifact’s supported quality-score range into five equal intervals and draws one score uniformly from each. It maps each draw to a physical parameter. All five sampled settings carry the label `continuous`; `Q1`–`Q5` identify the five fixed calibration conditions. For a sampled row, `metadata.sampling.origins[]` records the interval number (`target_index`, 0–4), its bounds (`quality_interval`), and the draw (`requested_quality_target`).

For example, one QN pair drew **34.0943** from the first interval **[20.0547, 34.5750)**. The mapping produced a waveform SNR of **6.4145 dB**. [Complete QN record](examples/mixed_dev_v1/valid.metadata.jsonl)

## Validation selection

The 960 pairs cover **480 speech and 480 music examples**. All 50 source groups are held out of the companion training file. Validation contains 96 exact identities and 216 pairs per artifact.

| Speech corpus | Pairs | Music corpus | Pairs |
|---|---:|---|---:|
| AISHELL-3 | 80 | GuitarSet (guitar) | 160 |
| EARS | 200 | MAESTRO (piano) | 160 |
| HiFiTTS-clean | 80 | VocalSet (singing) | 160 |
| VCTK | 120 | | |
| **Total speech** | **480** | **Total music** | **480** |

This split is for new training runs. Earlier project checkpoints may already have seen its validation sources. [Selection counts and overlap checks](examples/mixed_dev_v1/selection.json)

## Per-corpus counts

The [Table 2 statistics receipt](report_data/table2_corpus_statistics.json) includes the accepted production checkpoint and the full curated mixed split, with SHA-256 hashes for the inputs. It counts each saved reference clip once by WAV hash. For curated V2 it reports unique training pairs, balanced training rows, validation pairs, and identities in each column. [Manuscript LaTeX table](report_data/table2_corpus_statistics.tex)

To reproduce the receipt on NNN from the repository root, run `python3 scripts/verify_table2_corpus_statistics.py`. The script reads the frozen manifests and writes JSON to standard output.
