# Tingyu's ABX projector pilot on ODAQ (2026-11-30)

## What was compared

| Run | Projector | LLM / LoRA |
|---|---|---|
| B5277 (baseline) | Hwangbo stage-1 `checkpoint-5277` | Qwen2-Audio + stage-2 LoRA 2262 |
| CAPONLY | 5277 + 100 projector-only steps, caption loss | same, frozen |
| CAPABX | 5277 + 100 projector-only steps, caption + 0.25 x ABX loss | same, frozen |

Tingyu's continuations come from `nnn:/scratch/tingyup2/projects/AudioLM/experiments/abx/deadline_v1/` (copied to `$TINGYU_CKPTS`, sha256 checked). Their report is `$TINGYU_CKPTS/report.md`. The weights moved 1.1% (CAPONLY) and 1.3% (CAPABX) from 5277, measured by relative L2.
The baseline is the existing `serial-dac--stage1-5277--stage2-2262` run. All three runs use the same requests, prompts and greedy decoding.

Commands:
```
OUT_NAME=tingyu-abx--caption-only bash eval/eval-serial.sh dac $TINGYU_CKPTS/caption-only-projector $SERIAL_DAC_STAGE2/checkpoint-2262
OUT_NAME=tingyu-abx--caption-abx  bash eval/eval-serial.sh dac $TINGYU_CKPTS/caption-abx-projector  $SERIAL_DAC_STAGE2/checkpoint-2262
```
The full table is in `ranking_accuracy_tingyu.csv`.

## Ranking accuracy against listeners (516 significant pairs, 20 items)

| Metric | B5277 | CAPONLY | CAPABX |
|---|---|---|---|
| expected severity, direct question | **0.736** | 0.721 | 0.705 |
| expected severity, follow-up after description | **0.667** | 0.605 | 0.601 |
| CLAP text delta (standard prompt) | 0.706 | **0.744** | 0.723 |
| native JSON `estimated_severity` | 0.609 | 0.610 | 0.592 |
| severity words in description | 0.580 | 0.568 | 0.580 |
| *reference: CLAP audio-only* | *0.868* | | |
| *reference: one listener vs the other 25* | *0.933* | | |

Values are acc_sig: ties and missing values count 0.5. The 95% item-bootstrap CIs are about ±0.05–0.07 wide (see the CSV).

## Paired tests

Accuracy difference with a 95% item-bootstrap CI. McNemar p is computed over pairs, so it ignores clustering within items. **Read the CI first.**

| Comparison | direct | follow-up | CLAP delta | native severity |
|---|---|---|---|---|
| CAPONLY - B5277 | -0.016 [-0.057, +0.017] | -0.062 [-0.127, +0.000] | +0.037 [-0.023, +0.088] | +0.021 [-0.010, +0.055] |
| CAPABX - B5277 | -0.031 [-0.076, +0.012] | **-0.066 [-0.121, -0.012]** | +0.017 [-0.037, +0.067] | -0.008 [-0.061, +0.046] |
| **CAPABX - CAPONLY** | -0.016 [-0.043, +0.016] | -0.004 [-0.071, +0.074] | -0.019 [-0.056, +0.020] | -0.029 [-0.076, +0.014] |

## Findings

1. **ABX gives no measurable gain on ODAQ over caption-only.** No metric moves, and the point estimates are slightly negative. This matches Tingyu's synthetic result: 212 vs 213 of 240 ABX trials.
2. **Neither continuation beats the 5277 baseline.** Follow-up severity gets worse for both (about -0.06; the CI excludes 0 for CAPABX). The CLAP delta rises a little for CAPONLY, but its CI includes 0.
3. **Identical-reference controls are not fixed.** On her synthetic set, CAPABX said "none" on 3/40 identical pairs. On ODAQ the result is the same for all three runs:
   - Native JSON: `artifact` = none on 0 (B5277), 1 (CAPONLY) and 2 (CAPABX) of the 20 identical pairs.
   - Standard-prompt descriptions: none of the three ever says "no difference".
   - Direct expected severity on identical pairs: about 3.3 on the 1–5 scale for all three. Processed pairs get 3.6–3.9.
4. **Type naming barely changes.** The correct processing type is named in 32/34/36% of descriptions. SH described as low-pass drops from 12/20 (B5277) to 6/20 (CAPONLY) and 8/20 (CAPABX), which is the largest qualitative difference.
5. **Both continuations returned an empty description for LP_CreatureFromTheBlackjackTable / LP90** with the standard prompt. The baseline didn't. `compare_mushra.py` now handles empty descriptions: they are scored as missing.
6. Native JSON parses for 109 (CAPONLY) and 103 (CAPABX) of 160 pairs, compared with 106 for B5277.

Bottom line: 100 projector-only steps, with or without ABX, don't change ODAQ behaviour in a useful way. Like the other checkpoints, all three runs stay well below the audio-only CLAP baseline (0.868).
