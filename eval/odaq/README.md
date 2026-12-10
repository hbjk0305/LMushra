# ODAQ reference and processed audio evaluation

Evaluates a checkpoint on 160 ODAQ pairs: each reference against a processed
version (LP, PE, SH, TM, UN, including the LP35 and LP70 anchors) or against
itself as a control. The model's answers are compared with the ratings of the
26 ODAQ listeners. Run all commands from the repository root.

## 0. Point the requests at your ODAQ copy

Get the ODAQ listening test (audio and `ODAQ_results.csv`) and set the paths once:

```bash
ODAQ=/path/to/ODAQ_listening_test      # item folders + ODAQ_results.csv
RATINGS=$ODAQ/ODAQ_results.csv
CKPT=output/RUN/checkpoint-100         # your checkpoint
ENC=dac                                # or encodec
python eval/odaq/make_requests.py --odaq-root "$ODAQ"   # -> eval/odaq/requests.local.jsonl
```

## 1. Describe each pair

```bash
bash eval/eval-baseline.sh $ENC "$CKPT" eval/odaq/requests.local.jsonl
D=eval/odaq/<training>--<run>--<checkpoint>   # the folder printed by the script
python eval/odaq/analyze.py $D/predictions.jsonl                  # -> predictions.csv
```

- `processing method` comes from the audio paths. Both low-pass anchors are labeled `LP`, and identical reference pairs are labeled `reference`.
- `actual severity level` follows the order in `CONDITIONS`. The first
  condition, Q1, is `1` (strongest), and the last, Q5, is `5` (weakest). LP35 is `0.5`, LP70 is `1.5`, and the reference control is `999`.
- `LP`, `PE`, `SH`, `TM`, and `UN` indicate which text patterns matched the response. Multiple columns can be `True` for the same response.

## 2. Compare with the listeners

```bash
python eval/odaq/clap_score.py $D/predictions.jsonl               # -> predictions_clap.csv
python eval/odaq/compare_mushra.py $D/predictions.csv --ratings $RATINGS \
  --clap $D/predictions_clap.csv                                  # -> predictions_mushra.csv
```

`compare_mushra.py` adds the mean listener score to each pair and a
`word_severity` score from the description's wording, and prints Spearman
correlations with the listener scores.

## 3. Ask for a 1-5 severity rating

Directly, and after the model's own description:

```bash
python eval/odaq/severity_requests.py eval/odaq/requests.local.jsonl -o eval/odaq/severity_direct.jsonl
python eval/odaq/severity_requests.py eval/odaq/requests.local.jsonl \
  --followup $D/predictions.jsonl -o $D/severity_followup_requests.jsonl
bash eval/run-severity-probs.sh $ENC "$CKPT" eval/odaq/severity_direct.jsonl $D/severity_direct.jsonl
bash eval/run-severity-probs.sh $ENC "$CKPT" $D/severity_followup_requests.jsonl $D/severity_followup.jsonl
python eval/odaq/severity_probs.py $D/severity_direct.jsonl --mushra $D/predictions_mushra.csv
python eval/odaq/severity_probs.py $D/severity_followup.jsonl --mushra $D/predictions_mushra.csv
```

The score is the expected rating under the model's probabilities for "1".."5".

## 4. Ranking accuracy against the listeners

```bash
python eval/odaq/ranking_accuracy.py --ratings $RATINGS \
  words=$D/predictions_mushra.csv direct=$D/severity_direct_mushra.csv \
  followup=$D/severity_followup_mushra.csv -o $D/ranking_accuracy.csv
```

Within each item, every pair of conditions is checked: does the model order the
two the same way as the mean listener? `acc_sig` counts only pairs the listeners
separate significantly, with a 95% bootstrap CI. The table ends with the listener
ceiling (one listener vs the rest, and half vs half). Pass several checkpoints as
extra `NAME=...csv` arguments to compare them in one table.

## 5. Listen to the pairs next to the descriptions

```bash
python eval/odaq/listen_page.py $D/predictions.jsonl              # -> predictions_listen/
python eval/odaq/listen_page.py --serve $D/predictions_listen --port 8765
```

Open http://localhost:8765 (over SSH: `ssh -L 8765:localhost:8765 HOST`). Each
card has both players, the description, the matched processing types, and the
listener and CLAP scores. Filter by method, severity, or whether the right type
was named, and sort by listener score.

## Note

Many responses say that the processed audio loses high-frequency detail. One possible reason is that the training captions often describe spectral holes (SH) as a loss of high-frequency detail, too. The model also sometimes says the audio is slightly degraded when both inputs are the same reference clip. This suggests that its answers may not be well grounded in the audio.

One idea is to add a metadata classifier that reads the audio tokens after they pass through the projector. I would use the classifier's loss as an auxiliary loss alongside the main training loss to help the model learn audio features that distinguish different types of processing.


# Linear probes on frozen pre-LLM audio tokens (DAC checkpoint-14600 and EnCodec checkpoint-9400)

Balanced sample: 4096 train / 1024 valid from separate published metadata splits.

# Predict type of the processing

target classes: LP, QN, SH, UN

Representation
* degraded: degraded feature -> dim=4096
* paired: (reference, degraded, reference-degraded) -> dim=4096*3
 
| Model | Representation | Probe input | Clip accuracy | Clip macro-F1 | Token accuracy |
|---|---|---|---:|---:|---:|
| dac | mean | degraded | 78.61% | 0.7827 | - |
| dac | mean | paired | 99.71% | 0.9971 | - |
| dac | tokens | degraded | 73.93% | 0.7375 | 61.74% |
| dac | tokens | paired | 96.88% | 0.9691 | 88.34% |
| encodec | mean | degraded | 54.98% | 0.5387 | 54.98% |
| encodec | mean | paired | 78.71% | 0.7886 | 78.71% |
| encodec | tokens | degraded | 42.09% | 0.4167 | 36.57% |
| encodec | tokens | paired | 66.31% | 0.6680 | 52.82% |

Regression summary (`mean/paired`, validation; MAE in original units):

| Parameter | Min | Max | Train-mean MAE | DAC MAE | EnCodec MAE |
|---|---:|---:|---:|---:|---:|
| LP.cutoff_hz | 5000 | 15000 | 2518.77 | 996.325 | 2112.73 |
| QN.snr_db | 2.22851 | 23.206 | 5.9752 | 3.72166 | 5.79936 |
| SH.hole_probability | 0.1 | 0.7 | 0.162343 | 0.0391046 | 0.0955689 |
| UN.crossover_hz | 3000 | 10500 | 1984.66 | 2407.31 | 1967.25 |

Min/Max are the observed probe-training ranges from schema.json, used for target normalization; validation values are not clipped.

`mean` probes read mean-pooled full token sequences. `tokens` probes read 8 fixed, evenly spaced individual tokens per clip; clip results average their logits/predictions.å