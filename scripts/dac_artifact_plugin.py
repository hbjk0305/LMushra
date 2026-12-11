"""DAC artifact model: caption CE plus family/severity heads from chat_template_kwargs."""
import json
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dac_plugin import DacQwenLoader, DacQwenTemplate  # noqa: E402
from lmushra.artifact_supervision import (  # noqa: E402
    ArtifactProjector,
    artifact_heads_enabled,
    default_schema,
    encode_targets,
    load_builtin_schema,
)
from lmushra.dac_artifact import Qwen2AudioDacArtifact  # noqa: E402
from lmushra.dac_audio import load_projector_checkpoint  # noqa: E402
from swift.loss.causal_lm import CustomCrossEntropyLoss  # noqa: E402
from swift.loss.mapping import loss_map  # noqa: E402
from swift.model import ModelArch, ModelGroup, ModelMeta, register_model  # noqa: E402
from swift.template import register_template  # noqa: E402
from swift.template.templates.qwen import QwenTemplateMeta  # noqa: E402


def load_schema(config=None):
    path = os.environ.get('ARTIFACT_SCHEMA')
    if path:
        with open(path) as source:
            return json.load(source)
    return load_builtin_schema(config) if config is not None else default_schema()


class ArtifactLoader(DacQwenLoader):
    def get_model(self, model_dir, config, processor, model_kwargs):
        # Parent loads into a plain DacProjector. Artifact checkpoints include head
        # keys, so suppress loading until after wrapping.
        saved_checkpoint = os.environ.pop('PROJECTOR_CHECKPOINT', None)
        # Sentinel path that does not exist: parent skips load_projector_checkpoint.
        os.environ['PROJECTOR_CHECKPOINT'] = str(Path(model_dir) / '.artifact_defer_projector')
        try:
            model = super().get_model(model_dir, config, processor, model_kwargs)
        finally:
            if saved_checkpoint is not None:
                os.environ['PROJECTOR_CHECKPOINT'] = saved_checkpoint
            else:
                os.environ.pop('PROJECTOR_CHECKPOINT', None)

        model.__class__ = Qwen2AudioDacArtifact
        schema = load_schema(config)
        parameter = next(model.multi_modal_projector.parameters())
        model.multi_modal_projector = ArtifactProjector(
            model.multi_modal_projector, config.text_config.hidden_size, schema=schema).to(
                device=parameter.device, dtype=parameter.dtype)
        if saved_checkpoint is not None:
            os.environ['PROJECTOR_CHECKPOINT'] = saved_checkpoint
        load_projector_checkpoint(model.multi_modal_projector, model_dir)
        # Ablation: keep head weights in the checkpoint but stop updating them.
        if not artifact_heads_enabled():
            for module in (model.multi_modal_projector.family_head,
                           model.multi_modal_projector.severity_head):
                for param in module.parameters():
                    param.requires_grad_(False)

        config.lmushra_artifact_schema = schema
        previous = getattr(config, 'lmushra_artifact_weights', {}) or {}
        config.lmushra_artifact_weights = {
            'classification': float(os.environ.get(
                'ARTIFACT_CLS_WEIGHT', previous.get('classification', 1.0))),
            'regression': float(os.environ.get(
                'ARTIFACT_REG_WEIGHT', previous.get('regression', 0.5))),
        }
        if any(not math.isfinite(value) or value < 0 for value in config.lmushra_artifact_weights.values()):
            raise ValueError('Artifact loss weights must be finite and nonnegative')
        ignore = list(getattr(config, 'keys_to_ignore_at_inference', []) or [])
        for key in ('artifact_cls_loss', 'artifact_reg_loss', 'artifact_aux_loss',
                    'family_logits', 'severity_pred'):
            if key not in ignore:
                ignore.append(key)
        config.keys_to_ignore_at_inference = ignore
        for name in ('lmushra_artifact_schema', 'lmushra_artifact_weights', 'keys_to_ignore_at_inference'):
            setattr(model.config, name, getattr(config, name))
        return model


class ArtifactTemplateMixin:
    def _encode(self, inputs):
        encoded = super()._encode(inputs)
        if not artifact_heads_enabled():
            return encoded
        degradation = (inputs.chat_template_kwargs or {}).get('degradation')
        if degradation is None:
            return encoded
        if len(inputs.audios) != 2:
            raise ValueError('Artifact supervision requires exactly two audios: reference, degraded')
        schema = getattr(self, '_artifact_schema', None)
        if schema is None:
            schema = self._artifact_schema = load_schema(getattr(self, 'config', None))
        for key, value in encode_targets(degradation, schema).items():
            encoded[f'artifact_{key}'] = value
        return encoded

    def _data_collator(self, batch, *, padding_to=None):
        keys = ('artifact_categorical', 'artifact_numeric', 'artifact_numeric_mask')
        presence = [keys[0] in item for item in batch]
        if any(presence) and not all(presence):
            raise ValueError('Cannot mix labeled and unlabeled artifact examples')
        clean = [{k: v for k, v in item.items() if k not in keys} for item in batch]
        result = super()._data_collator(clean, padding_to=padding_to)
        if all(presence):
            for key, dtype in zip(keys, (torch.long, torch.float32, torch.bool)):
                result[key] = torch.tensor([item[key] for item in batch], dtype=dtype)
        return result


class ArtifactTemplate(ArtifactTemplateMixin, DacQwenTemplate):
    pass


class ArtifactLoss(CustomCrossEntropyLoss):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        if trainer.template.sequence_parallel_size != 1:
            raise ValueError('Artifact loss currently requires sequence_parallel_size=1')

    def __call__(self, outputs, labels, **kwargs):
        text = super().__call__(outputs, labels, **kwargs)
        # Caption CE alone, so validation can be compared across auxiliary weights.
        self.last_caption_ce = text.detach()
        if self.trainer is not None and not getattr(self, 'suppress_metrics', False):
            mode = 'train' if self.trainer.model.training else 'eval'
            self.trainer.custom_metrics[mode]['caption_ce'].update(self.last_caption_ce)
        if not artifact_heads_enabled():
            return text
        auxiliary = outputs.get('artifact_aux_loss')
        if auxiliary is None:
            raise ValueError('Artifact loss requires auxiliary labels and the artifact model '
                             '(or set ARTIFACT_HEADS=0 to train caption-only)')
        if self.trainer is not None:
            mode = 'train' if self.trainer.model.training else 'eval'
            for name in ('artifact_cls_loss', 'artifact_reg_loss'):
                value = outputs.get(name)
                if value is not None:
                    self.trainer.custom_metrics[mode][name].update(value.detach())
        num_items = kwargs.get('num_items_in_batch')
        if num_items is not None:
            # Swift/HF normalizes text by all accumulated supervised tokens.
            # Apply the same microbatch share so accumulation does not amplify aux.
            auxiliary = auxiliary * ((labels[:, 1:] != -100).sum().to(auxiliary.device) / num_items)
        return text + auxiliary


loss_map['dac_artifact'] = ArtifactLoss
register_template(QwenTemplateMeta('qwen2_audio_dac_artifact', template_cls=ArtifactTemplate), exist_ok=True)
register_model(ModelMeta(
    'qwen2_audio_dac_artifact', [ModelGroup([])], loader=ArtifactLoader,
    template='qwen2_audio_dac_artifact', model_arch=ModelArch.qwen2_audio, is_multimodal=True,
    requires=['transformers>=4.48,<4.49', 'descript-audio-codec==1.0.0', 'librosa'],
    tags=['audio']), exist_ok=True)
