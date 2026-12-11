"""Family and severity heads on top of a language-model projector."""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_ARTIFACT_LABELS = ('LP', 'SH', 'UN', 'QN')


def artifact_heads_enabled() -> bool:
    """Family/severity heads default on; set ARTIFACT_HEADS=0 to ablate them."""
    value = os.environ.get('ARTIFACT_HEADS', '1').strip().lower()
    return value not in ('0', 'false', 'off', 'no')


def default_schema() -> Dict[str, Any]:
    return {
        'artifacts': list(DEFAULT_ARTIFACT_LABELS),
        'artifact_to_id': {name: index for index, name in enumerate(DEFAULT_ARTIFACT_LABELS)},
    }


def load_builtin_schema(config=None) -> Dict[str, Any]:
    schema = getattr(config, 'lmushra_artifact_schema', None) if config is not None else None
    return schema or default_schema()


def encode_targets(degradation: Mapping[str, Any], schema: Mapping[str, Any]) -> Dict[str, Any]:
    """Encode chat_template_kwargs.degradation into tensors for the auxiliary loss."""
    artifact = degradation['artifact']
    severity = float(degradation['severity'])
    mapping = schema.get('artifact_to_id') or {
        name: index for index, name in enumerate(schema.get('artifacts', DEFAULT_ARTIFACT_LABELS))
    }
    if artifact not in mapping:
        raise ValueError(f'Unknown artifact {artifact!r}; expected one of {sorted(mapping)}')
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f'severity must be in [0, 1], got {severity}')
    return {
        'categorical': int(mapping[artifact]),
        'numeric': severity,
        'numeric_mask': True,
    }


def mean_pool_clips(features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Mean-pool padded clip features with their true lengths. Shape: [N, D]."""
    if features.ndim != 3:
        raise ValueError(f'features must have shape [clips, time, dim], got {tuple(features.shape)}')
    if lengths.ndim != 1 or lengths.shape[0] != features.shape[0]:
        raise ValueError('lengths must have shape [clips]')
    if (lengths <= 0).any():
        raise ValueError('clip lengths must be positive')
    mask = torch.arange(features.shape[1], device=features.device)[None] < lengths[:, None]
    masked = features.masked_fill(~mask.unsqueeze(-1), 0)
    return masked.sum(dim=1) / lengths.to(features.dtype).unsqueeze(-1)


def reference_minus_degraded(pooled: torch.Tensor) -> torch.Tensor:
    """Pair clips as reference-then-degraded and return degraded - reference."""
    if pooled.ndim != 2:
        raise ValueError(f'pooled must have shape [clips, dim], got {tuple(pooled.shape)}')
    if pooled.shape[0] % 2 != 0:
        raise ValueError(f'clip count must be even (reference, degraded), got {pooled.shape[0]}')
    reference = pooled[0::2]
    degraded = pooled[1::2]
    return degraded - reference


class ArtifactProjector(nn.Module):
    """Language projector plus family/severity heads on reference-degraded deltas."""

    def __init__(self, language_projector: nn.Module, hidden_size: int, schema: Optional[Mapping[str, Any]] = None):
        super().__init__()
        self.language_projector = language_projector
        self.schema = dict(schema or default_schema())
        artifacts = self.schema.get('artifacts', DEFAULT_ARTIFACT_LABELS)
        self.num_classes = len(artifacts)
        self.family_head = nn.Linear(hidden_size, self.num_classes)
        self.severity_head = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.language_projector(features)

    def predict_from_delta(self, delta: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            'family_logits': self.family_head(delta),
            'severity': self.severity_head(delta).squeeze(-1),
        }

    def compute_head_outputs(
            self,
            language_features: torch.Tensor,
            lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pooled = mean_pool_clips(language_features, lengths)
        delta = reference_minus_degraded(pooled)
        return self.predict_from_delta(delta)

    def auxiliary_losses(
            self,
            language_features: torch.Tensor,
            lengths: torch.Tensor,
            categorical: torch.Tensor,
            numeric: torch.Tensor,
            numeric_mask: Optional[torch.Tensor] = None,
            classification_weight: float = 1.0,
            regression_weight: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.compute_head_outputs(language_features, lengths)
        family_logits = outputs['family_logits']
        severity_pred = outputs['severity']
        if categorical.shape[0] != family_logits.shape[0]:
            raise ValueError(
                f'categorical labels ({categorical.shape[0]}) must match pairs ({family_logits.shape[0]})')
        cls_loss = F.cross_entropy(family_logits, categorical.long())
        if numeric_mask is None:
            numeric_mask = torch.ones_like(numeric, dtype=torch.bool)
        if numeric_mask.any():
            reg_loss = F.mse_loss(severity_pred[numeric_mask], numeric[numeric_mask].to(severity_pred.dtype))
        else:
            reg_loss = severity_pred.new_zeros(())
        aux = classification_weight * cls_loss + regression_weight * reg_loss
        return {
            'artifact_cls_loss': cls_loss,
            'artifact_reg_loss': reg_loss,
            'artifact_aux_loss': aux,
            'family_logits': family_logits,
            'severity_pred': severity_pred,
        }
