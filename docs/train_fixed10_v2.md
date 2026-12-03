# Train on the DeepMUSHRA V2 caption pilot

This guide reproduces the historical 4,000-pair pilot. For upcoming training, use the matched files in the [curated V2 dataset guide](curated_v2_dataset.md).

The pilot training file on **NNN** is

```text
/scratch/tingyup2/projects/AudioLM/annotations/fixed10-caption-repair-v1/release/train.jsonl
```

Use this file for prose caption SFT. It contains 4,000 ordered pairs with 400 exact identities and 900 each of LP, SH, UN and QN. Each row has `messages` and two `audios`, reference first and processed second. The WAVs are 10-second, 44.1 kHz mono files at their original NNN paths. Run from an account with read access to those paths.

### Set up the training checkout

Use your own checkout of `hwangbo/train` on NNN. For a new checkout, run the following in your own project directory, then follow the training branch’s Python, CUDA and model setup. The commands below use the team’s DAC encoder at the dataset’s native sample rate. [Training environment and codec weights](https://github.com/hbjk0305/LMushra/blob/4d94134ff31360de63fba1549c6999f74b7ea86e/README.md#setup)

```bash
git clone --branch hwangbo/train --recurse-submodules https://github.com/hbjk0305/LMushra.git LMushra-training
cd LMushra-training
```

From that checkout, activate your training environment and set the paths. The single-GPU example uses GPU 0; set the index to your assigned GPU.

```bash
project=/scratch/tingyup2/projects/AudioLM
train="$project/annotations/fixed10-caption-repair-v1/release/train.jsonl"
valid="$project/production/phase1_real_speech_music_v2/views/caption_sft/valid.jsonl"
export NPROC_PER_NODE=1 CUDA_VISIBLE_DEVICES=0
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
wc -l "$train" "$valid"
```

Expected counts are **4,000 train and 729 validation**. The improved layer is training-only. The validation file uses the original V2 prose captions and the same user prompt. Its 709 changed pairs and 20 identities come from two MAESTRO groups disjoint from all 916 training groups. Use it for a like-for-like comparison with the previous captions. Its coverage is limited to piano.

### Train a new DAC projector and LoRA adapters

The existing DAC launcher accepts dataset overrides. This command uses both V2 manifests and replaces the launcher's 100-step default with one epoch. Outputs go to your training checkout.

```bash
(
  unset LMUSHRA_PROJECTOR_CHECKPOINT
  bash scripts/train_dac_dummy_100.sh \
    --dataset "$train" --val_dataset "$valid" \
    --max_steps -1 --num_train_epochs 1 \
    --eval_strategy epoch --save_strategy epoch \
    --output_dir "$PWD/output/fixed10-caption-dac"
)
```

### Train LoRA with an existing stage-one projector

Set `PROJECTOR_CHECKPOINT` to your team's full stage-one **DAC** checkpoint directory. Use the same base model and DAC weights used to train that projector. Passing both manifest paths after the checkpoint tells the two-stage launcher to consume the published prompts and targets directly. Keep the checkpoint path with the resulting adapter for inference. [Two-stage launcher](https://github.com/hbjk0305/LMushra/blob/4d94134ff31360de63fba1549c6999f74b7ea86e/scripts/train_mushra_two_stage.sh)

```bash
bash scripts/train_mushra_two_stage.sh lora dac "$PROJECTOR_CHECKPOINT" \
  "$train" "$valid" \
  --eval_strategy epoch --save_strategy epoch \
  --output_dir "$PWD/output/fixed10-caption-stage2-dac"
```

### Other files and the matched control

| Resource | Intended use |
|---|---|
| `release/train.structured.jsonl` | The same 4,000 pairs with JSON assistant targets. Changed-pair perceptual severity is `null`. The commands above use prose targets for both splits. |
| `release/train.metadata.jsonl` and `release/train.ids.jsonl` | Audit caption decisions, evidence and ordered pair IDs. The student inputs come from the training JSONL alone. |
| `$project/production/phase1_real_speech_music_v2/views/pilots/identity_10/caption.jsonl` | Original V2 prose control. For a matched experiment, replace only `train` and use a separate output directory. |
| `$project/production/phase1_real_speech_music_v2/views/caption_sft/train.jsonl` | Full V2 prose population with its original caption policy and class mix. The repaired captions and fixed 10% exposure apply to the pilot. |

The pilot release records full loader and waveform checks. For this handoff, the train and validation manifests were rechecked for readable audio, pair order, common prompts and split disjointness. Both launcher command lines were checked without starting model optimization. [Caption policy, examples and verification](fixed10_caption_repair_pilot.md)
