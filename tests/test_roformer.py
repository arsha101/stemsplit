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
    runs: list[str] = []
    out_of_memory = False
    left_only = False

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
        FakeSeparator.runs.append(self.model)
        if FakeSeparator.left_only:  # a lopsided "model": hears only the left channel
            return {"Vocals": frames * np.array([1.0, 0.0], dtype=np.float32)}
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
    FakeSeparator.runs = []
    FakeSeparator.out_of_memory = False
    FakeSeparator.left_only = False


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
    assert separator.model == roformer.MODELS[2]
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


# --- maximum quality ------------------------------------------------------------


def test_maximum_quality_runs_the_voice_model_both_ways():
    song = _song()
    out = get_engine("roformer", quality="max").separate(song, SR, stems=2)
    np.testing.assert_allclose(out["vocals"], song * 0.3, atol=1e-5)
    np.testing.assert_allclose(out["vocals"] + out["music"], song, atol=1e-5)
    assert FakeSeparator.runs == [roformer.MODELS[2]] * 2
    # each model keeps its own chunk settings (the voice model's are already the best)
    assert all("mdxc_params" not in s.options for s in FakeSeparator.created)


def test_voice_model_is_the_bleedless_one_picked_by_ear():
    assert roformer.MODELS[2] == "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt"
    assert roformer.MAX_VOICE_MODELS == (roformer.MODELS[2],)


def test_maximum_quality_swaps_the_mirrored_pass_back():
    FakeSeparator.left_only = True
    song = _song()
    out = get_engine("roformer", quality="max").separate(song, SR, stems=2)
    # Normal pass: left only. Mirrored pass: right only, put back on the right.
    np.testing.assert_allclose(out["vocals"], song / 2, atol=1e-5)


def test_maximum_quality_four_stems_split_the_music_after_the_voice():
    song = _song()
    out = get_engine("roformer", quality="max").separate(song, SR, stems=4)
    assert list(out) == ["vocals", "drums", "bass", "other"]
    np.testing.assert_allclose(out["vocals"], song * 0.3, atol=1e-5)
    music = song * 0.7  # what the four-stem model gets
    np.testing.assert_allclose(out["drums"], music * 0.2, atol=1e-5)
    np.testing.assert_allclose(out["bass"], music * 0.2, atol=1e-5)
    # guitar, piano, other, and the voice the voice models left in the music
    np.testing.assert_allclose(out["other"], music * 0.6, atol=1e-5)
    np.testing.assert_allclose(sum(out.values()), song, atol=1e-5)
    assert FakeSeparator.runs[-2:] == [roformer.MODELS[4]] * 2


def test_maximum_quality_mono_and_other_rates():
    song = _song(channels=1, sr=22050)
    out = get_engine("roformer", quality="max").separate(song, 22050, stems=4)
    assert all(a.shape == song.shape for a in out.values())


def test_normal_quality_runs_one_model_once_with_its_own_settings():
    get_engine("roformer").separate(_song(), SR, stems=4)
    assert FakeSeparator.runs == [roformer.MODELS[4]]
    assert "mdxc_params" not in FakeSeparator.created[0].options


def test_unknown_quality_is_refused():
    with pytest.raises(ValueError, match="quality"):
        get_engine("roformer", quality="ultra")


def test_quality_reaches_the_laptop_fallback_and_colab():
    from stemsplit.engines.remote import ColabEngine

    assert ColabEngine(url="https://x.gradio.live", quality="max").quality == "max"
    auto = AutoEngine(url="", fallback=("roformer",), quality="max")
    auto.separate(_song(), SR, stems=2)
    assert auto.used == "laptop (roformer)"
    assert len(FakeSeparator.runs) == 2  # the maximum-quality passes


def test_quality_options_on_the_page_and_command_line(tmp_path):
    from stemsplit.audio import save_audio
    from stemsplit.cli import build_parser
    from stemsplit.webui import QUALITY_LABELS, api_separate

    assert list(QUALITY_LABELS.values()) == ["normal", "max"]
    assert build_parser().parse_args(["song.mp3", "-Q", "max"]).quality == "max"
    song = save_audio(tmp_path / "song.wav", _song(peak=0.9), SR)
    api_separate(str(song), 2, "roformer", "max")
    assert len(FakeSeparator.runs) == 2
    FakeSeparator.runs = []
    api_separate(str(song), 2, "roformer", "nonsense")  # falls back to normal
    assert len(FakeSeparator.runs) == 1
