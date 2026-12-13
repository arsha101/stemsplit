import numpy as np
import pytest
import soundfile as sf

from stemsplit.audio import load_audio, save_audio


def _tone(sr, seconds=0.5, channels=2):
    t = np.arange(int(sr * seconds)) / sr
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    return np.tile(x, (channels, 1)).astype(np.float32)


@pytest.mark.parametrize("sr", [22050, 48000])
def test_wav_round_trip_keeps_rate_and_shape(tmp_path, sr):
    audio = _tone(sr)
    path = save_audio(tmp_path / "tone.wav", audio, sr)
    loaded, loaded_sr = load_audio(path)
    assert loaded_sr == sr
    assert loaded.shape == audio.shape
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, audio, atol=1e-3)


def test_mono_file_loads_as_one_channel(tmp_path):
    path = tmp_path / "mono.wav"
    sf.write(path, _tone(16000, channels=1)[0], 16000)
    loaded, sr = load_audio(path)
    assert loaded.shape == (1, 8000)
    assert sr == 16000


def test_resample_on_load(tmp_path):
    path = save_audio(tmp_path / "tone.wav", _tone(48000), 48000)
    loaded, sr = load_audio(path, sr=24000)
    assert sr == 24000
    assert loaded.shape == (2, 12000)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "nope.wav")


def test_save_flac_and_creates_parent_dirs(tmp_path):
    out = save_audio(tmp_path / "a" / "b" / "tone", _tone(22050), 22050, fmt="flac")
    assert out.suffix == ".flac"
    assert out.exists()


def test_wav_keeps_every_sample_exactly_even_loud_peaks(tmp_path):
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal((2, 1000)) * 0.8).astype(np.float32)
    audio[0, 10] = 3.0  # louder than full scale: an editor can still turn it down
    path = save_audio(tmp_path / "exact.wav", audio, 8000)
    loaded, _ = load_audio(path)
    assert np.array_equal(loaded, audio)


def test_flac_clips_to_valid_range(tmp_path):
    loud = np.full((1, 100), 3.0, dtype=np.float32)
    path = save_audio(tmp_path / "loud.flac", loud, 8000, fmt="flac")
    loaded, _ = load_audio(path)
    assert loaded.max() <= 1.0
