# LMushra

Two-stage MUSHRA training for Qwen2-Audio-7B-Instruct with a frozen DAC or
EnCodec encoder. Stage 1 trains the audio projector. Stage 2 freezes that
projector and trains LoRA adapters in the language model.

## Training environment

From the repository root, use Python 3.12 and a CUDA GPU with BF16 support.
Install PyTorch, torchaudio, and torchvision for your CUDA version, then run:

```bash
git submodule update --init --recursive
python -m pip install -r requirements_hwangbo.txt tensorboard
```

## Training data

Copy the five source JSONL manifests in [data/mushra-sample/](data/mushra-sample/)
and replace the example paths and labels with your own. Use absolute WAV paths
in reference-then-processed order. The sample contains manifests only.

Keep `train.balanced.jsonl` and `train.balanced.ids.jsonl` in the same row order.
Training metadata joins by `pair_id`, and validation metadata uses the
zero-based `caption_row`. The launcher applies the [MUSHRA rubric](scripts/mushra_rubric.txt)
and converts the captions and labels into JSON targets with `severity`,
`degradation_type`, and `description`.

## Train both stages

```bash
NISQA_DATASET_DIR=/absolute/path/to/manifests \
  bash scripts/train_mushra_two_stage.sh serial dac
```

Replace `dac` with `encodec` to use EnCodec. The launcher splits training rows
70/30 between the projector and LoRA stages, shares the validation set, and
passes the latest stage 1 checkpoint to stage 2 automatically. Keep both
checkpoints under `output/serial-<encoder>-stage1.*/` and
`output/serial-<encoder>-stage2.*/` to use the trained adapter.

For evaluation, see [eval/odaq/README.md](eval/odaq/README.md).

### [Optional] Projector-only CE and auxilliary loss warmup training
For DAC/EnCodec, early joint SFT (random projector + LoRA) can look unstable or
ignore audio. A staged **projector-only CE warmup** before
full quality-description SFT is documented in
[`docs/projector_warmup_plan.md`](docs/projector_warmup_plan.md).

```bash
# Stage 1a: frozen LLM, trainable projector, single-audio NISQA captions.
bash scripts/train_projector_warmup.sh dac
```

## Synthetic dataset releases

[Corrective captions and the SH comparison pilot](docs/corrective_dataset_releases.md) lists the NNN training and validation paths, output fields, and matched baseline.

## Train on curated V2 with speech and music validation

On **NNN**, pair the balanced training manifest (10% identical pairs and 22.5% each of LP, SH, UN and QN) with the 960-pair speech and music validation manifest.

```bash
root=/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2_curated_half_v1/mixed_dev_v1
train="$root/train.balanced.jsonl"
valid="$root/valid.caption.jsonl"
```

[V2 files, example rows, sampling intervals and validation split](docs/curated_v2_dataset.md)

## Available Training and Inference Datasets

For V1 experiments, choose a published audio–text export on **NNN**. Each example pairs a 10-second, 44.1 kHz mono reference with its degraded version. Counts below refer to distinct audio pairs within each dataset.

| Dataset | Examples | Train / Validation | Caption strategies | Recommended use |
|---|---:|---:|---|---|
| [Full Synthetic Dataset](docs/dataset_handoff_guide.md#full-synthetic-dataset) | 999,773 | 964,747 / 35,026 | Calibrated LLM | Large-scale pseudo-label training |
| [Matched POC Dataset](docs/dataset_handoff_guide.md#matched-poc-dataset) | 1,025 | 982 / 43 | Technical template, metadata LLM, calibrated LLM | Small-scale training and controlled ablations |
| [Strict Reasoned Pilot](docs/dataset_handoff_guide.md#strict-reasoned-pilot) | 44 retained from 64 attempted | 36 / 8 | Technical template, metadata LLM, calibrated LLM | Projector smoke test and caption diagnostics |

### Caption strategies

| Strategy | Teacher input | Training target |
|---|---|---|
| `technical_template` | DSP parameters | Technical processing description |
| `metadata_llm` | Processing metadata + signal evidence | Acoustic difference description |
| `calibrated_llm` | Metadata + ODAQ quality prior | Acoustic difference + provisional quality impact |

The two small sets overlap the full population. Choose one dataset and one caption strategy per experiment. The LLM descriptions are metadata-grounded pseudo-labels with no independent human perceptual verification.

- **[Caption strategies and real examples](docs/dataset_handoff_guide.md#caption-strategies)** — compare three targets for the same audio.
- **[Quick start](docs/dataset_handoff_guide.md#quick-start)** — select a split, inspect its audio and metadata, and use the existing training and inference scripts.
- **[Supporting Data and Calibration Resources](docs/supporting_data_and_calibration.md)** — original audio checkpoint, ODAQ listener partition, human scores, frozen mappings and caption diagnostics.

## Generating audio for a new corpus

The CPU generator supports LP, SH, UN and QN. Use a common release and environment across workers. The published datasets above can be consumed directly.

<details>
<summary>Generator installation and sampling example</summary>

Use Python 3.10 and the pinned numerical dependencies so team fingerprints match.
No GPU, model weights, ODAQ download or ms-swift installation is needed.

```bash
git clone https://github.com/hbjk0305/LMushra.git
cd LMushra
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-generator.txt
python -m pip install --no-deps -e .
python -m pytest -q tests/test_degradations.py tests/test_pipeline.py tests/test_sampling_v2.py
deepmushra-data profile
```

The existing `mapped-poc-1` default is preserved. Opt into **`mapped-poc-v2`** for
`odaq_knots`, bounded `quality_target` (explicit/uniform/stratified), or `hybrid`
sampling with request provenance, skip reports and deterministic deduplication.
The four audio algorithms and frozen ODAQ-informed calibration curves are reused.

```bash
python -m deepmushra_data build --profile mapped-poc-v2 --sampling-mode hybrid \
  --manifest /path/to/sources.jsonl --dataset-id my-corpus-v1 --clip-seconds 8 \
  --output data/my-corpus-v1 --audio-prefix data/my-corpus-v1
```

See the [sampling recipe and three pilot commands](docs/synthetic_sampling_recipe.md)
and [actual pilot results](docs/synthetic_sampling_pilot_report.md). Quality estimates
are provisional transfers; synthetic human ratings remain unknown. Rich labels stay
in sidecars, and the paired AudioLM `messages`/`audios` format is unchanged.

</details>

For source manifests, recording-group splits, sharded builds and portable audio paths, see the [team generator workflow](docs/team_generator_workflow.md). Use the [versioned sampling recipe](docs/synthetic_sampling_recipe.md) for current profile selection. Retain source provenance and licenses, group all derivatives of a recording in one split, and run `deepmushra-data check-export` on generated bundles.

## Detailed documentation

- [Production caption prompt, validation rules and results](docs/caption_generation_overview.md)
- [Quality mapping rules and figures](docs/final_mapping_report.md)
- [Generator and mapping design](docs/mapped_generators_poc.md)
