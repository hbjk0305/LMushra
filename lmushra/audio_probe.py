"""Fixed-slice audio-use probes and caption-split filtering.

Warmup is working only when teacher-forced CE satisfies normal < silence and
normal < shuffle. Shuffling swaps clips and must be re-encoded: placeholder
length follows waveform length.
"""
import copy
import json
import random
from pathlib import Path

import torch


def should_probe(step: int, interval: int) -> bool:
    return interval > 0 and step > 0 and step % interval == 0


def silence_waveforms(rows, degraded_only=False):
    """Same tokens and captions, with waveforms replaced by zeros.

    When ``degraded_only`` is true (two-clip ref/degraded rows), only index-1
    waveforms are zeroed so token counts stay valid.
    """
    silenced = []
    for row in rows:
        if 'input_features' not in row:
            raise KeyError('encoded row has no input_features')
        updated = dict(row)
        waves = [torch.as_tensor(wave) for wave in row['input_features']]
        if degraded_only:
            if len(waves) != 2:
                raise ValueError(f'degraded_only silence expects 2 clips, got {len(waves)}')
            updated['input_features'] = [waves[0], torch.zeros_like(waves[1])]
        else:
            updated['input_features'] = [torch.zeros_like(wave) for wave in waves]
        silenced.append(updated)
    return silenced


def derange_audios(records, seed=0):
    """Move each clip to a different slot. Captions stay with their example."""
    records = copy.deepcopy(records)
    slots = [(i, j) for i, record in enumerate(records) for j in range(len(record['audios']))]
    if len(slots) < 2:
        return records
    order = list(range(len(slots)))
    rng = random.Random(seed)
    for _ in range(32):
        rng.shuffle(order)
        if all(source != dest for dest, source in enumerate(order)):
            break
    else:
        order = order[1:] + order[:1]
    clips = [records[i]['audios'][j] for i, j in slots]
    for dest, source in enumerate(order):
        i, j = slots[dest]
        records[i]['audios'][j] = clips[source]
    return records


def swap_degraded_audios(records, seed=0):
    """Exchange only degraded clips (index 1). References and captions stay put."""
    records = copy.deepcopy(records)
    if len(records) < 2:
        return records
    for record in records:
        if len(record.get('audios') or []) != 2:
            raise ValueError('swap_degraded_audios expects exactly two audios per row')
    degraded = [record['audios'][1] for record in records]
    order = list(range(len(degraded)))
    rng = random.Random(seed)
    for _ in range(32):
        rng.shuffle(order)
        if all(source != dest for dest, source in enumerate(order)):
            break
    else:
        order = order[1:] + order[:1]
    for dest, source in enumerate(order):
        records[dest]['audios'][1] = degraded[source]
    return records


def family_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if logits.numel() == 0:
        return float('nan')
    return float((logits.argmax(dim=-1) == labels).float().mean().item())


def severity_correlation(pred: torch.Tensor, target: torch.Tensor) -> float:
    if pred.numel() < 2:
        return float('nan')
    pred = pred.detach().float().reshape(-1)
    target = target.detach().float().reshape(-1)
    pred_c = pred - pred.mean()
    target_c = target - target.mean()
    denom = pred_c.norm() * target_c.norm()
    if float(denom) == 0.0:
        return float('nan')
    return float((pred_c * target_c).sum().item() / float(denom))


def filter_by_audio_count(records, n_audios):
    return [record for record in records if len(record.get('audios') or []) == n_audios]


def write_filtered_split(source_dir, output_dir, n_audios):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ('train', 'valid'):
        source = source_dir / f'{split}.jsonl'
        if not source.is_file():
            raise FileNotFoundError(f'Missing {source}')
        records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        kept = filter_by_audio_count(records, n_audios)
        if not kept:
            raise ValueError(f'No examples with {n_audios} audio clip(s) in {source}')
        (output_dir / f'{split}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in kept))
        counts[split] = len(kept)
    return counts
