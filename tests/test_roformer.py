"""The Roformer engine, tested with stand-ins for the AI package (fast, no GPU)."""

import sys
import types

import numpy as np
import pytest
from helpers import hide_packages

from stemsplit.engines import EngineUnavailableError, get_engine, roformer
from stemsplit.engines.remote import AutoEngine

SR = 44100
# What the stand-in "model" returns, as a share of the song, per output name.
FOUR_PARTS = {"Vocals": 0.3, "Drums": 0.2, "Bass": 0.2, "Guitar": 0.1, "Piano": 0.1, "Other": 0.1}


class FakeSeparator:
    created: list["FakeSeparator"] = []
    out_of_memory = False

    def __init__(self, **options):
        self.options = options
        self.model = None
        self.torch_device = "cpu"
        FakeSeparator.created.append(self)

    def load_model(self, name):
        self.model = name
        self.threshold_at_load = getattr(self, "normalization_threshold", 0.9)

    def _separate_file(self, frames, return_numpy=False):  # used when diffq is missing
        assert return_numpy
        return self.separate_numpy(frames, 44100)

    def separate_numpy(self, frames, sample_rate):
        assert frames.ndim == 2 and frames.shape[1] == 2 and sample_rate == 44100
        if FakeSeparator.out_of_memory:
            raise sys.modules["torch"].cuda.OutOfMemoryError("full")
        if self.model == roformer.MODELS[2]:
            return {"Vocals": frames * 0.3, "Instrumental": frames * 0.7}
        return {name: frames * share for name, share in FOUR_PARTS.items()}


@pytest.fixture(autouse=True)
def fake_ai(monkeypatch, tmp_path):
    try:
        import torch  # noqa: F401  (real PyTorch when installed)
    except ImportError:  # e.g. on GitHub's test machines: a small stand-in

        class OutOfMemoryError(RuntimeError):
            pass

        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = type("Tensor", (), {})  # SciPy looks for this
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False, empty_cache=lambda: None, OutOfMemoryError=OutOfMemoryError
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
    package = types.ModuleType("audio_separator")
    separator = types.ModuleType("audio_separator.separator")
    separator.Separator = FakeSeparator
    package.separator = separator
    monkeypatch.setitem(sys.modules, "audio_separator", package)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", separator)
    monkeypatch.setenv("STEMSPLIT_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(roformer, "_loaded", {"model": None, "separator": None})
    FakeSeparator.created = []
    FakeSeparator.out_of_memory = False


def _song(channels=2, seconds=1.0, sr=SR, peak=1.4):
    rng = np.random.default_rng(1)
    audio = rng.standard_normal((channels, int(sr * seconds))).astype(np.float32)
    return audio * (peak / np.abs(audio).max())


def test_music_and_voice_add_up_exactly_and_keep_the_volume():
    song = _song()
    out = get_engine("roformer").separate(song, SR, stems=2)
    assert tuple(out) == ("vocals", "music")
    assert np.allclose(out["vocals"], song * 0.3, atol=1e-5)  # not turned down
    assert np.allclose(out["vocals"] + out["music"], song, atol=1e-6)
    (separator,) = FakeSeparator.created
    assert separator.model == roformer.MODELS[2] == "vocals_mel_band_roformer.ckpt"
    assert separator.threshold_at_load >= 1e6  # level changes switched off
    assert "normalization_threshold" not in separator.options  # (it only accepts <= 1)


def test_four_stems_put_guitar_and_piano_into_other():
    song = _song()
    out = get_engine("roformer").separate(song, SR, stems=4)
    assert tuple(out) == ("vocals", "drums", "bass", "other")
    assert FakeSeparator.created[-1].model == "BS-Roformer-SW.ckpt"
    assert np.allclose(out["drums"], song * 0.2, atol=1e-5)
    assert np.allclose(out["other"], song * 0.3, atol=1e-5)  # guitar + piano + other
    assert np.allclose(sum(out.values()), song, atol=1e-5)


def test_other_sample_rates_and_mono_come_back_the_same_shape():
    song = _song(channels=1, sr=22050)
    out = get_engine("roformer").separate(song, 22050, stems=2)
    for stem in out.values():
        assert stem.shape == song.shape


def test_the_model_is_loaded_once_for_several_songs():
    engine = get_engine("roformer")
    engine.separate(_song(), SR, stems=2)
    get_engine("roformer").separate(_song(), SR, stems=2)
    assert len(FakeSeparator.created) == 1


def test_models_are_stored_in_the_stemsplit_folder(tmp_path):
    get_engine("roformer").separate(_song(), SR, stems=2)
    assert FakeSeparator.created[0].options["model_file_dir"] == str(tmp_path / "models")


def test_missing_package_explains_how_to_install(monkeypatch):
    hide_packages(monkeypatch, "audio_separator")
    with pytest.raises(EngineUnavailableError, match="stemsplit-install-ai"):
        get_engine("roformer").separate(_song(), SR, stems=2)


def test_full_gpu_memory_lets_auto_use_the_next_engine(monkeypatch):
    hide_packages(monkeypatch, "demucs")
    FakeSeparator.out_of_memory = True
    engine = AutoEngine(fallback=("roformer", "demucs"))
    out = engine.separate(_song(seconds=3.0), SR, stems=2)
    assert engine.used == "laptop (dsp)"
    assert "roformer could not run" in engine.note
    assert set(out) == {"vocals", "music"}


def test_auto_uses_the_best_ai_on_the_laptop_without_colab():
    engine = AutoEngine()
    engine.separate(_song(), SR, stems=2)
    assert engine.used == "laptop (roformer)"


def test_colab_is_asked_for_the_best_ai_by_default():
    from stemsplit.engines.remote import ColabEngine

    assert ColabEngine().remote_engine == "roformer"


def test_web_page_offers_the_best_ai():
    from stemsplit.webui import ENGINE_LABELS

    assert "roformer" in ENGINE_LABELS.values()
    assert next(iter(ENGINE_LABELS.values())) == "auto"
