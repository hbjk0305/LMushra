"""Swift callback: normal / silence / shuffle CE, and projector checkpoints.

Register with `--external_plugins ./scripts/audio_use_probe.py --callbacks audio_use_probe`.
The codec loader replaces `multi_modal_projector` after `from_pretrained`, so a full
checkpoint cannot be reloaded as `--model`. This callback writes `multi_modal_projector.pt`.

For two-clip AudioLM rows, silence zeros only the degraded waveform and shuffle swaps
only degraded clips. When ARTIFACT_HEADS is on, also logs family accuracy and severity
correlation on the normal probe slice.
"""
import json
import os

import torch

from lmushra.artifact_supervision import artifact_heads_enabled
from lmushra.audio_probe import (
    derange_audios,
    family_accuracy,
    severity_correlation,
    should_probe,
    silence_waveforms,
    swap_degraded_audios,
)
from lmushra.dac_audio import save_projector_state
from swift.callbacks import TrainerCallback
from swift.callbacks.mapping import callbacks_map
from swift.utils import get_logger

logger = get_logger()


def _distributed() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _rank() -> int:
    return torch.distributed.get_rank() if _distributed() else 0


def _barrier() -> None:
    if _distributed():
        torch.distributed.barrier()


def _unwrap(trainer):
    accelerator = getattr(trainer, 'accelerator', None)
    if accelerator is not None:
        return accelerator.unwrap_model(trainer.model)
    return getattr(trainer.model, 'module', trainer.model)


def _two_clip_layout(raw_rows) -> bool:
    return bool(raw_rows) and all(len(row.get('audios') or []) == 2 for row in raw_rows)


class AudioUseProbeCallback(TrainerCallback):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.interval = int(os.environ.get('AUDIO_PROBE_INTERVAL', '500'))
        self.n_examples = int(os.environ.get('AUDIO_PROBE_EXAMPLES', '100'))
        self.seed = int(os.environ.get('AUDIO_PROBE_SEED', '0'))
        self._normal = None
        self._silence = None
        self._shuffled = None
        self._two_clip = False
        self._stop_hits = 0
        self._prev_severity = None

    def on_train_begin(self, args, state, control, **kwargs):
        model = _unwrap(self.trainer)
        # freeze_aligner=false re-enables the whole projector; put heads back to sleep for ablation.
        if not artifact_heads_enabled():
            projector = getattr(model, 'multi_modal_projector', None)
            if projector is not None and hasattr(projector, 'family_head'):
                for module in (projector.family_head, projector.severity_head):
                    for param in module.parameters():
                        param.requires_grad_(False)
        if _rank() != 0:
            return
        names = [name for name, param in model.named_parameters() if param.requires_grad]
        logger.info('Trainable parameters (%d): %s', len(names), names)

    def on_save(self, args, state, control, **kwargs):
        self._save_projector(os.path.join(args.output_dir, f'checkpoint-{state.global_step}'))

    def on_train_end(self, args, state, control, **kwargs):
        self._save_projector(args.output_dir)

    def on_step_end(self, args, state, control, **kwargs):
        if not should_probe(state.global_step, self.interval):
            return
        dataset = getattr(self.trainer, 'eval_dataset', None)
        if dataset is None or len(dataset) == 0:
            if _rank() == 0:
                logger.warning('Skipping audio-use probe: no eval dataset')
            return
        self._ensure_rows()
        # Every rank must run the same forwards, then meet again before the next
        # training collective. Returning early on rank 0 deadlocks DDP.
        _barrier()
        model = self.trainer.model
        was_training = model.training
        model.eval()
        try:
            losses = {}
            caption = {}
            for name, rows in (
                    ('normal', self._normal), ('silence', self._silence), ('shuffle', self._shuffled)):
                total, caption_ce = self._mean_loss(rows)
                losses[name] = total
                caption[f'{name}_caption'] = caption_ce
            head_metrics = self._head_metrics(self._normal) if artifact_heads_enabled() else {}
        finally:
            model.train(was_training)
        used = losses['normal'] < losses['silence'] and losses['normal'] < losses['shuffle']
        caption_used = (
            caption['normal_caption'] < caption['silence_caption']
            and caption['normal_caption'] < caption['shuffle_caption'])
        record = {
            'step': state.global_step, **losses, 'audio_used': used,
            **caption, 'caption_audio_used': caption_used, **head_metrics,
        }
        _barrier()
        if _rank() == 0:
            if head_metrics:
                logger.info(
                    'audio_probe step=%s normal=%.4f silence=%.4f shuffle=%.4f audio_used=%s '
                    'caption=%.4f caption_silence=%.4f caption_shuffle=%.4f caption_audio_used=%s '
                    'family_acc=%.4f severity_corr=%.4f',
                    state.global_step, losses['normal'], losses['silence'], losses['shuffle'], used,
                    caption['normal_caption'], caption['silence_caption'], caption['shuffle_caption'],
                    caption_used,
                    head_metrics.get('family_accuracy', float('nan')),
                    head_metrics.get('severity_correlation', float('nan')))
            else:
                logger.info(
                    'audio_probe step=%s normal=%.4f silence=%.4f shuffle=%.4f audio_used=%s '
                    'caption=%.4f caption_silence=%.4f caption_shuffle=%.4f caption_audio_used=%s',
                    state.global_step, losses['normal'], losses['silence'], losses['shuffle'], used,
                    caption['normal_caption'], caption['silence_caption'], caption['shuffle_caption'],
                    caption_used)
            path = os.path.join(args.output_dir, 'audio_use_probes.jsonl')
            with open(path, 'a') as stream:
                stream.write(json.dumps(record) + '\n')
        # All ranks apply the same stop rule so DDP stays aligned.
        if self._should_stop_early(record):
            self._stop_hits += 1
            if self._stop_hits >= 2:
                if _rank() == 0:
                    logger.info('Early stop: two consecutive probes meet caption/head criteria')
                control.should_training_stop = True
        else:
            self._stop_hits = 0
        severity = record.get('severity_correlation')
        if severity is not None and severity == severity:
            self._prev_severity = severity
        # Rank 0 logging must finish before either rank enters the next collective.
        _barrier()

    def _should_stop_early(self, record) -> bool:
        # AUDIO_EARLY_STOP=0 keeps every coefficient/pool run on the same step budget.
        if os.environ.get('AUDIO_EARLY_STOP', '1').strip().lower() in ('0', 'false', 'off', 'no'):
            return False
        # Gate on caption CE. The combined probe loss includes the auxiliary term,
        # which makes silence/shuffle look worse even when the caption is not using audio.
        if not record.get('caption_audio_used'):
            return False
        if not artifact_heads_enabled():
            return False
        family = record.get('family_accuracy')
        severity = record.get('severity_correlation')
        if family is None or family <= 0.25:
            return False
        if severity is None or severity != severity:
            return False
        # Flat = no improvement vs the previous probe.
        if self._prev_severity is None:
            return False
        return severity <= self._prev_severity + 1e-4

    def _save_projector(self, directory):
        if _rank() != 0:
            return
        path = save_projector_state(_unwrap(self.trainer).multi_modal_projector, directory)
        logger.info('Saved projector to %s', path)

    def _ensure_rows(self):
        if self._normal is not None:
            return
        source = getattr(self.trainer.eval_dataset, 'dataset', self.trainer.eval_dataset)
        n = min(self.n_examples, len(source))
        raw = [source[i] for i in range(n)]
        template = self.trainer.template
        self._two_clip = _two_clip_layout(raw)
        self._normal = [_encode(template, row) for row in raw]
        self._silence = silence_waveforms(self._normal, degraded_only=self._two_clip)
        if self._two_clip:
            swapped = swap_degraded_audios(raw, self.seed)
            self._shuffled = [_encode(template, row) for row in swapped]
        else:
            self._shuffled = [_encode(template, row) for row in derange_audios(raw, self.seed)]

    def _mean_loss(self, rows):
        total = 0.0
        caption_total = 0.0
        loss_fn = getattr(self.trainer, 'compute_loss_func', None)
        if loss_fn is not None:
            loss_fn.suppress_metrics = True
        try:
            for row in rows:
                batch = self.trainer.template.data_collator([row])
                batch = self.trainer._prepare_inputs(batch)
                with torch.no_grad():
                    loss = self.trainer.compute_loss(self.trainer.model, batch)
                total += float(loss.detach().float().cpu())
                caption = getattr(loss_fn, 'last_caption_ce', None) if loss_fn is not None else None
                caption_total += float(caption.detach().float().cpu()) if caption is not None else float(
                    loss.detach().float().cpu())
        finally:
            if loss_fn is not None:
                loss_fn.suppress_metrics = False
        n = len(rows)
        return total / n, caption_total / n

    _FORWARD_KEYS = (
        'input_ids', 'attention_mask', 'position_ids', 'inputs_embeds',
        'input_features', 'feature_attention_mask',
        'artifact_categorical', 'artifact_numeric', 'artifact_numeric_mask',
    )

    def _head_metrics(self, rows):
        logits_list = []
        labels_list = []
        pred_list = []
        target_list = []
        for row in rows:
            if 'artifact_categorical' not in row:
                continue
            batch = self.trainer.template.data_collator([row])
            batch = self.trainer._prepare_inputs(batch)
            forward_batch = {k: batch[k] for k in self._FORWARD_KEYS if k in batch}
            with torch.no_grad():
                outputs = self.trainer.model(**forward_batch)
            family = getattr(outputs, 'family_logits', None)
            severity = getattr(outputs, 'severity_pred', None)
            if family is None or severity is None:
                continue
            logits_list.append(family.detach().float().cpu())
            labels_list.append(batch['artifact_categorical'].detach().cpu())
            pred_list.append(severity.detach().float().cpu())
            target_list.append(batch['artifact_numeric'].detach().float().cpu())
        if not logits_list:
            return {}
        return {
            'family_accuracy': family_accuracy(torch.cat(logits_list), torch.cat(labels_list)),
            'severity_correlation': severity_correlation(torch.cat(pred_list), torch.cat(target_list)),
        }


def _encode(template, row):
    encoded = template.encode(row, return_length=True)
    return encoded[0] if isinstance(encoded, list) else encoded


callbacks_map['audio_use_probe'] = AudioUseProbeCallback
