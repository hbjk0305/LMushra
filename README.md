# LMushra

Two-stage MUSHRA training for Qwen2-Audio-7B-Instruct with a frozen DAC or
EnCodec encoder. Stage 1 trains the audio projector. Stage 2 freezes that
projector and trains LoRA adapters in the language model.

## Setup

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
