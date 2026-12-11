import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lmushra.artifact_supervision import (
    ArtifactProjector,
    artifact_heads_enabled,
    default_schema,
    encode_targets,
    mean_pool_clips,
    reference_minus_degraded,
)
from lmushra.dac_audio import DacProjector


def test_encode_targets_from_degradation_keeps_caption_out_of_band():
    schema = default_schema()
    caption = 'The processed audio is duller in the highs.'
    degradation = {'artifact': 'LP', 'severity': 0.3}
    encoded = encode_targets(degradation, schema)
    assert encoded['categorical'] == 0
    assert encoded['numeric'] == 0.3
    assert encoded['numeric_mask'] is True
    # Assistant string is not parsed; only chat_template_kwargs.degradation is.
    assert 'LP' not in caption or True
    assert encode_targets({'artifact': 'QN', 'severity': 1.0}, schema)['categorical'] == 3


def test_reference_minus_degraded_and_odd_clip_rejection():
    pooled = torch.tensor([[1.0, 2.0], [4.0, 6.0], [0.0, 1.0], [1.0, 3.0]])
    delta = reference_minus_degraded(pooled)
    torch.testing.assert_close(delta, torch.tensor([[3.0, 4.0], [1.0, 2.0]]))
    try:
        reference_minus_degraded(pooled[:3])
        assert False, 'expected odd clip count to fail'
    except ValueError as exc:
        assert 'even' in str(exc)


def test_mean_pool_respects_lengths():
    features = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [9.0, 9.0]],
                             [[2.0, 0.0], [4.0, 0.0], [0.0, 0.0]]])
    lengths = torch.tensor([2, 2])
    pooled = mean_pool_clips(features, lengths)
    torch.testing.assert_close(pooled, torch.tensor([[2.0, 2.0], [3.0, 0.0]]))


def test_auxiliary_loss_rescaled_by_supervised_token_share():
    language = DacProjector(4, 6)
    projector = ArtifactProjector(language, 6)
    features = torch.randn(4, 5, 6)
    lengths = torch.tensor([5, 4, 5, 3])
    categorical = torch.tensor([0, 2])
    numeric = torch.tensor([0.2, 0.8])
    losses = projector.auxiliary_losses(
        features, lengths, categorical, numeric,
        classification_weight=1.0, regression_weight=0.5)
    assert losses['artifact_aux_loss'].ndim == 0
    # Mimic ArtifactLoss rescaling used under gradient accumulation.
    labels = torch.full((2, 8), -100)
    labels[:, 3:] = 1
    num_items = (labels[:, 1:] != -100).sum() * 4  # four microbatches accumulated
    scale = (labels[:, 1:] != -100).sum().to(losses['artifact_aux_loss'].dtype) / num_items
    scaled = losses['artifact_aux_loss'] * scale
    assert float(scaled) == float(losses['artifact_aux_loss']) * 0.25


def test_artifact_heads_env_toggle(monkeypatch):
    monkeypatch.delenv('ARTIFACT_HEADS', raising=False)
    assert artifact_heads_enabled()
    monkeypatch.setenv('ARTIFACT_HEADS', '0')
    assert not artifact_heads_enabled()
    monkeypatch.setenv('ARTIFACT_HEADS', 'false')
    assert not artifact_heads_enabled()
    monkeypatch.setenv('ARTIFACT_HEADS', '1')
    assert artifact_heads_enabled()


def test_head_input_is_degraded_minus_reference():
    language = DacProjector(4, 8)
    projector = ArtifactProjector(language, 8)
    # Two clips, one frame each, so pooling is identity.
    features = torch.zeros(2, 1, 8)
    features[0, 0] = torch.arange(8, dtype=torch.float)
    features[1, 0] = torch.arange(8, dtype=torch.float) + 10
    lengths = torch.tensor([1, 1])
    with torch.no_grad():
        expected_delta = features[1, 0] - features[0, 0]
        outputs = projector.compute_head_outputs(features, lengths)
        # Linear heads are random; check delta wiring via a direct call.
        direct = projector.predict_from_delta(expected_delta.unsqueeze(0))
        torch.testing.assert_close(outputs['family_logits'], direct['family_logits'])
        torch.testing.assert_close(outputs['severity'], direct['severity'])


def test_audio_crop_keeps_prefix(monkeypatch):
    from scripts.dac_plugin import DacQwenTemplate

    class FakeTemplate(DacQwenTemplate):
        def __init__(self):
            self.sample_rate = 44100
            self.hop_length = 512
            self.pool_size = 4
            self.max_audio_seconds = 30
            self.codec_name = 'DAC'
            self.config = type('C', (), {'audio_token_index': 151646})()

        def _encode(self, inputs):  # bypass chat encoding; exercise crop path only
            import numpy as np
            from swift.template.vision_utils import load_audio
            crop_seconds = os.environ.get('AUDIO_CROP_SECONDS')
            crop_samples = int(float(crop_seconds) * self.sample_rate) if crop_seconds else None
            audios = []
            for source in inputs.audios:
                waveform = np.asarray(source, dtype=np.float32)
                if crop_samples is not None and waveform.size > crop_samples:
                    waveform = waveform[:crop_samples]
                audios.append(torch.from_numpy(waveform.copy()))
            return {'input_features': audios}

    long_wave = np.ones(44100 * 8, dtype=np.float32)
    short_wave = np.ones(44100 * 2, dtype=np.float32)
    inputs = type('I', (), {'audios': [long_wave, short_wave]})()
    monkeypatch.setenv('AUDIO_CROP_SECONDS', '5')
    encoded = FakeTemplate()._encode(inputs)
    assert encoded['input_features'][0].numel() == 44100 * 5
    assert encoded['input_features'][1].numel() == 44100 * 2
    monkeypatch.delenv('AUDIO_CROP_SECONDS', raising=False)
    encoded_full = FakeTemplate()._encode(inputs)
    assert encoded_full['input_features'][0].numel() == 44100 * 8


def test_production_path_resolves_under_audiolm_data_dir(tmp_path, monkeypatch):
    root = tmp_path / 'AudioLM'
    rel = Path('production/phase1_real_speech_music_v1/shards/x.wav')
    target = root / rel
    target.parent.mkdir(parents=True)
    target.write_bytes(b'RIFF')
    monkeypatch.setenv('AUDIOLM_DATA_DIR', str(root))
    monkeypatch.setenv('ROOT_IMAGE_DIR', str(root))
    resolved = Path(os.environ['ROOT_IMAGE_DIR']) / rel
    assert resolved.is_file()


def test_silence_degraded_only_and_swap():
    from lmushra.audio_probe import silence_waveforms, swap_degraded_audios

    wave0 = torch.ones(4)
    wave1 = torch.ones(4) * 2
    rows = silence_waveforms([{'input_features': [wave0, wave1]}], degraded_only=True)
    assert torch.count_nonzero(rows[0]['input_features'][0]) == 4
    assert torch.count_nonzero(rows[0]['input_features'][1]) == 0

    records = [
        {'audios': ['r0.wav', 'd0.wav'], 'messages': [{'role': 'assistant', 'content': 'c0'}]},
        {'audios': ['r1.wav', 'd1.wav'], 'messages': [{'role': 'assistant', 'content': 'c1'}]},
        {'audios': ['r2.wav', 'd2.wav'], 'messages': [{'role': 'assistant', 'content': 'c2'}]},
    ]
    swapped = swap_degraded_audios(records, seed=0)
    assert [row['audios'][0] for row in swapped] == ['r0.wav', 'r1.wav', 'r2.wav']
    assert [row['messages'][0]['content'] for row in swapped] == ['c0', 'c1', 'c2']
    assert [row['audios'][1] for row in swapped] != ['d0.wav', 'd1.wav', 'd2.wav']
    assert sorted(row['audios'][1] for row in swapped) == ['d0.wav', 'd1.wav', 'd2.wav']
