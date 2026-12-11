"""Qwen2-Audio with DAC encoder and ArtifactProjector (family + severity heads)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from transformers.models.qwen2_audio.modeling_qwen2_audio import Qwen2AudioCausalLMOutputWithPast

from lmushra.artifact_supervision import artifact_heads_enabled
from lmushra.dac_audio import Qwen2AudioDac


@dataclass
class Qwen2AudioDacArtifactOutput(Qwen2AudioCausalLMOutputWithPast):
    artifact_cls_loss: Optional[torch.FloatTensor] = None
    artifact_reg_loss: Optional[torch.FloatTensor] = None
    artifact_aux_loss: Optional[torch.FloatTensor] = None
    family_logits: Optional[torch.FloatTensor] = None
    severity_pred: Optional[torch.FloatTensor] = None


class Qwen2AudioDacArtifact(Qwen2AudioDac):
    """DAC Qwen2-Audio with reference/degraded family and severity heads.

    The plugin wraps ``multi_modal_projector`` in ``ArtifactProjector`` and may
    reassign ``model.__class__`` to this type after the DAC loader finishes.
    """

    codec_template = 'qwen2_audio_dac_artifact'

    def forward(
            self,
            input_ids=None,
            input_features=None,
            attention_mask=None,
            feature_attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            artifact_categorical=None,
            artifact_numeric=None,
            artifact_numeric_mask=None,
            artifact_cls_weight=None,
            artifact_reg_weight=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        cache_length = 0
        if past_key_values is not None:
            cache_length = (past_key_values.get_seq_length() if hasattr(past_key_values, 'get_seq_length')
                            else past_key_values[0][0].shape[-2])

        artifact_outputs = None
        if inputs_embeds is None and input_features is not None and cache_length == 0:
            if input_ids is None or feature_attention_mask is None:
                raise ValueError(f'{self.codec_name} audio requires input_ids and feature_attention_mask')
            inputs_embeds = self.get_input_embeddings()(input_ids)
            features, lengths = self.audio_tower(input_features, feature_attention_mask)
            if features.shape[0] % 2 != 0:
                raise ValueError(
                    f'clip count must be even (reference then degraded), got {features.shape[0]}')
            projector_parameter = next(self.multi_modal_projector.parameters())
            features = self.multi_modal_projector(
                features.to(projector_parameter.device, projector_parameter.dtype))

            if artifact_heads_enabled() and artifact_categorical is not None:
                weights = getattr(self.config, 'lmushra_artifact_weights', {}) or {}
                cls_w = float(artifact_cls_weight if artifact_cls_weight is not None
                              else weights.get('classification', 1.0))
                reg_w = float(artifact_reg_weight if artifact_reg_weight is not None
                              else weights.get('regression', 0.5))
                numeric = artifact_numeric
                if numeric is None:
                    numeric = torch.zeros(
                        artifact_categorical.shape[0], device=features.device, dtype=features.dtype)
                artifact_outputs = self.multi_modal_projector.auxiliary_losses(
                    language_features=features,
                    lengths=lengths,
                    categorical=artifact_categorical,
                    numeric=numeric,
                    numeric_mask=artifact_numeric_mask,
                    classification_weight=cls_w,
                    regression_weight=reg_w,
                )

            valid = torch.arange(features.shape[1], device=lengths.device)[None] < lengths[:, None]
            flat = features[valid.to(features.device)]
            audio_mask = input_ids.eq(self.config.audio_token_index)
            if audio_mask.sum().item() != flat.shape[0]:
                raise ValueError(
                    f'{self.codec_name} audio tokens/features mismatch: {audio_mask.sum().item()} vs '
                    f'{flat.shape[0]}; use the {self.codec_template} template')
            inputs_embeds = inputs_embeds.masked_scatter(
                audio_mask.to(inputs_embeds.device).unsqueeze(-1).expand_as(inputs_embeds),
                flat.to(inputs_embeds.device, inputs_embeds.dtype))

        outputs = super().forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        if not return_dict:
            result = (outputs.loss, outputs.logits) + outputs[2:]
            return result

        return Qwen2AudioDacArtifactOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            attention_mask=getattr(outputs, 'attention_mask', attention_mask),
            artifact_cls_loss=None if artifact_outputs is None else artifact_outputs['artifact_cls_loss'],
            artifact_reg_loss=None if artifact_outputs is None else artifact_outputs['artifact_reg_loss'],
            artifact_aux_loss=None if artifact_outputs is None else artifact_outputs['artifact_aux_loss'],
            family_logits=None if artifact_outputs is None else artifact_outputs['family_logits'],
            severity_pred=None if artifact_outputs is None else artifact_outputs['severity_pred'],
        )
