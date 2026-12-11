"""Train only family/severity heads on a frozen warmed projector.

DAC stays frozen. The language projector is loaded from a warmup checkpoint and
frozen. Fresh linear heads are trained on the reference-minus-degraded pooled
embedding, then scored on the validation split. The same head initialization is
used for every projector so the comparison is the representation, not a head
that was already trained.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from lmushra.artifact_supervision import (
    ArtifactProjector,
    default_schema,
    mean_pool_clips,
    reference_minus_degraded,
)
from lmushra.audio_probe import family_accuracy, severity_correlation
from lmushra.dac_audio import DacAudioTower, DacProjector

SAMPLE_RATE = 44100
HOP_LENGTH = 512
LATENT_DIM = 1024
LABELS = {name: index for index, name in enumerate(('LP', 'SH', 'UN', 'QN'))}


def resolve_root() -> Path:
    env = os.environ.get('AUDIOLM_DATA_DIR')
    if env:
        return Path(env)
    for candidate in (Path('/data/jackiel4/data/AudioLM'), Path('/scratch/jackiel4/data/AudioLM')):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError('Set AUDIOLM_DATA_DIR')


def load_rows(path: Path, root: Path, crop_samples: int):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        degradation = record['chat_template_kwargs']['degradation']
        artifact = degradation['artifact']
        if artifact not in LABELS:
            raise ValueError(f'Unknown artifact {artifact}')
        audios = record['audios']
        if len(audios) != 2:
            raise ValueError('Expected reference and degraded audio')
        rows.append({
            'ref': root / audios[0],
            'deg': root / audios[1],
            'family': LABELS[artifact],
            'severity': float(degradation['severity']),
        })
    if not rows:
        raise ValueError(f'No rows in {path}')
    return rows, crop_samples


def read_wave(path: Path, crop_samples: int) -> torch.Tensor:
    audio, sample_rate = sf.read(path, dtype='float32', always_2d=False)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f'{path} is {sample_rate} Hz, expected {SAMPLE_RATE}')
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.size > crop_samples:
        audio = audio[:crop_samples]
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Bad waveform {path}')
    return torch.from_numpy(np.ascontiguousarray(audio))


def build_tower(pool_size: int, device: torch.device) -> DacAudioTower:
    import dac

    checkpoint = os.environ.get('DAC_MODEL_PATH')
    if not checkpoint:
        checkpoint = dac.utils.download(model_type='44khz', model_bitrate='8kbps', tag='0.0.1')
    codec = dac.DAC.load(checkpoint).cpu().float().eval()
    tower = DacAudioTower(codec.encoder, SAMPLE_RATE, HOP_LENGTH, pool_size)
    return tower.to(device)


@torch.no_grad()
def embed_split(rows, crop_samples, tower, projector, device, batch_pairs):
    """One pass: frozen DAC, frozen projector, keep only pair deltas."""
    deltas = []
    family = []
    severity = []
    for start in range(0, len(rows), batch_pairs):
        batch = rows[start:start + batch_pairs]
        waves = []
        for row in batch:
            waves.append(read_wave(row['ref'], crop_samples))
            waves.append(read_wave(row['deg'], crop_samples))
        sample_lengths = torch.tensor([wave.numel() for wave in waves])
        padded = nn.utils.rnn.pad_sequence(waves, batch_first=True).unsqueeze(1).to(device)
        mask = (torch.arange(padded.shape[-1], device=device)[None] < sample_lengths.to(device)[:, None]).long()
        encoded, frame_lengths = tower(padded, mask)
        projected = projector.language_projector(encoded.to(dtype=torch.bfloat16))
        pooled = mean_pool_clips(projected.float(), frame_lengths)
        deltas.append(reference_minus_degraded(pooled).cpu())
        family.extend(row['family'] for row in batch)
        severity.extend(row['severity'] for row in batch)
        done = min(start + batch_pairs, len(rows))
        if start == 0 or (start // batch_pairs) % 50 == 0 or done == len(rows):
            print(f'embedded {done}/{len(rows)} pairs', flush=True)
    return torch.cat(deltas), torch.tensor(family), torch.tensor(severity, dtype=torch.float32)


def load_frozen_projector(path: Path, device: torch.device) -> ArtifactProjector:
    language = DacProjector(LATENT_DIM, 4096)
    projector = ArtifactProjector(language, 4096, schema=default_schema())
    state = torch.load(path, map_location='cpu', weights_only=True)
    projector.load_state_dict(state)
    projector.to(device=device, dtype=torch.bfloat16)
    for parameter in projector.language_projector.parameters():
        parameter.requires_grad_(False)
    projector.language_projector.eval()
    torch.manual_seed(0)
    projector.family_head.reset_parameters()
    projector.severity_head.reset_parameters()
    projector.family_head.to(dtype=torch.float32)
    projector.severity_head.to(dtype=torch.float32)
    return projector


def train_heads(deltas, family, severity, val_deltas, val_family, val_severity, epochs, batch_size, lr, device):
    family_head = nn.Linear(deltas.shape[1], 4).to(device)
    severity_head = nn.Linear(deltas.shape[1], 1).to(device)
    torch.manual_seed(0)
    family_head.reset_parameters()
    severity_head.reset_parameters()
    optimizer = torch.optim.AdamW([*family_head.parameters(), *severity_head.parameters()], lr=lr)
    history = []
    count = deltas.shape[0]
    for epoch in range(1, epochs + 1):
        order = torch.randperm(count)
        family_head.train()
        severity_head.train()
        total = 0.0
        seen = 0
        for start in range(0, count, batch_size):
            index = order[start:start + batch_size]
            batch = deltas[index].to(device)
            target = family[index].to(device)
            score = severity[index].to(device)
            logits = family_head(batch)
            pred = severity_head(batch).squeeze(-1)
            loss = F.cross_entropy(logits, target) + F.mse_loss(pred, score)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * index.numel()
            seen += index.numel()
        metrics = evaluate(family_head, severity_head, val_deltas, val_family, val_severity, device)
        metrics['epoch'] = epoch
        metrics['train_loss'] = total / seen
        history.append(metrics)
        print(
            f"epoch {epoch} train_loss={metrics['train_loss']:.4f} "
            f"val_acc={metrics['family_accuracy']:.4f} val_sev={metrics['severity_correlation']:.4f} "
            f"val_mse={metrics['severity_mse']:.4f}",
            flush=True)
    return history


@torch.no_grad()
def evaluate(family_head, severity_head, deltas, family, severity, device, batch_size=1024):
    family_head.eval()
    severity_head.eval()
    logits = []
    pred = []
    for start in range(0, deltas.shape[0], batch_size):
        batch = deltas[start:start + batch_size].to(device)
        logits.append(family_head(batch).cpu())
        pred.append(severity_head(batch).squeeze(-1).cpu())
    logits = torch.cat(logits)
    pred = torch.cat(pred)
    return {
        'family_accuracy': family_accuracy(logits, family),
        'severity_correlation': severity_correlation(pred, severity),
        'severity_mse': float(F.mse_loss(pred, severity)),
    }


def majority_baseline(family: torch.Tensor) -> float:
    counts = torch.bincount(family, minlength=4).float()
    return float((counts.max() / counts.sum()).item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-jsonl', type=Path, required=True)
    parser.add_argument('--valid-jsonl', type=Path, required=True)
    parser.add_argument('--projector', action='append', required=True,
                        help='name=path, repeat for each frozen projector')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--crop-seconds', type=float, default=10.0)
    parser.add_argument('--pool-size', type=int, default=4)
    parser.add_argument('--encode-batch', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device)
    root = resolve_root()
    crop_samples = int(args.crop_seconds * SAMPLE_RATE)
    train_rows, _ = load_rows(args.train_jsonl, root, crop_samples)
    valid_rows, _ = load_rows(args.valid_jsonl, root, crop_samples)
    print(f'train={len(train_rows)} valid={len(valid_rows)} crop={args.crop_seconds}s pool={args.pool_size}', flush=True)

    tower = build_tower(args.pool_size, device)
    results = {'projectors': {}}
    baseline = None
    for item in args.projector:
        name, path = item.split('=', 1)
        print(f'=== {name} {path}', flush=True)
        projector = load_frozen_projector(Path(path), device)
        train_delta, train_family, train_severity = embed_split(
            train_rows, crop_samples, tower, projector, device, args.encode_batch)
        valid_delta, valid_family, valid_severity = embed_split(
            valid_rows, crop_samples, tower, projector, device, args.encode_batch)
        del projector
        if baseline is None:
            baseline = majority_baseline(valid_family)
            results['majority_accuracy'] = baseline
            print(f'validation majority-class accuracy={baseline:.4f}', flush=True)
        history = train_heads(
            train_delta, train_family, train_severity,
            valid_delta, valid_family, valid_severity,
            args.epochs, args.batch_size, args.lr, device)
        best_acc = max(history, key=lambda row: row['family_accuracy'])
        best_sev = max(history, key=lambda row: row['severity_correlation'])
        results['projectors'][name] = {
            'checkpoint': path,
            'history': history,
            'best_family_accuracy': best_acc,
            'best_severity_correlation': best_sev,
            'final': history[-1],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(
            f"{name} best_acc={best_acc['family_accuracy']:.4f} @epoch {best_acc['epoch']} "
            f"best_sev={best_sev['severity_correlation']:.4f} @epoch {best_sev['epoch']}",
            flush=True)
    print(f'wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
