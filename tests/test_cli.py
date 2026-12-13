import numpy as np
import pytest
from helpers import hide_packages

import stemsplit
from stemsplit.audio import load_audio, save_audio
from stemsplit.cli import main
from stemsplit.demo import make_demo_song

SR = 22050


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    mix, _ = make_demo_song(sr=SR, seconds=3.0)
    return save_audio(tmp_path_factory.mktemp("in") / "my song.wav", mix, SR)


def test_four_stems_into_new_folder(song, tmp_path, capsys):
    out_dir = tmp_path / "new" / "dir"
    assert main([str(song), "-o", str(out_dir), "-e", "dsp", "--quiet"]) == 0
    folder = out_dir / "my song"
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["bass.wav", "drums.wav", "other.wav", "vocals.wav"]
    vocals, sr = load_audio(folder / "vocals.wav")
    assert sr == SR and vocals.shape[0] == 2
    assert str(folder / "vocals.wav") in capsys.readouterr().out


def test_music_voice_mode(song, tmp_path):
    assert main([str(song), "-o", str(tmp_path), "--mode", "music-voice", "-e", "dsp", "-q"]) == 0
    names = sorted(p.name for p in (tmp_path / "my song").iterdir())
    assert names == ["music.wav", "vocals.wav"]
    mix, _ = load_audio(song)
    vocals, _ = load_audio(tmp_path / "my song" / "vocals.wav")
    music, _ = load_audio(tmp_path / "my song" / "music.wav")
    assert np.allclose(vocals + music, mix, atol=2e-3)


def test_flac_output(song, tmp_path):
    assert main([str(song), "-o", str(tmp_path), "--format", "flac", "-e", "dsp", "-q"]) == 0
    assert (tmp_path / "my song" / "vocals.flac").exists()


def test_several_inputs(song, tmp_path):
    other = save_audio(tmp_path / "second.wav", load_audio(song)[0][:, :SR], SR)
    assert main([str(song), str(other), "-o", str(tmp_path / "out"), "-e", "dsp", "-q"]) == 0
    assert (tmp_path / "out" / "my song" / "drums.wav").exists()
    assert (tmp_path / "out" / "second" / "drums.wav").exists()


def test_missing_input_exits_2(tmp_path, capsys):
    assert main([str(tmp_path / "nope.wav")]) == 2
    assert "not found" in capsys.readouterr().err


def test_demucs_not_installed_gives_install_hint(song, tmp_path, capsys, monkeypatch):
    hide_packages(monkeypatch, "demucs")  # make `import demucs` fail
    assert main([str(song), "-o", str(tmp_path), "--engine", "demucs", "-q"]) == 2
    assert 'pip install "stemsplit[ai]"' in capsys.readouterr().err


def test_make_demo(tmp_path):
    target = tmp_path / "demo.wav"
    assert main(["--make-demo", str(target), "-q"]) == 0
    audio, sr = load_audio(target)
    assert sr == 44100 and audio.shape[0] == 2


def test_no_arguments_shows_usage(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert stemsplit.__version__ in capsys.readouterr().out


def test_colab_url_can_be_saved_on_its_own(capsys):
    from stemsplit.config import get_colab_url

    assert main(["--colab-url", "abc.gradio.live"]) == 0
    assert get_colab_url() == "https://abc.gradio.live/"
    assert "Colab link saved" in capsys.readouterr().err


def test_colab_engine_without_link_exits_2(song, tmp_path, capsys):
    assert main([str(song), "-o", str(tmp_path), "-e", "colab", "-q"]) == 2
    assert "Colab link" in capsys.readouterr().err


def test_auto_without_colab_link_says_where_it_ran(song, tmp_path, capsys, monkeypatch):
    hide_packages(monkeypatch, "audio_separator", "demucs")  # keep the test fast: no AI
    assert main([str(song), "-o", str(tmp_path), "--colab-url", "", "--mode", "music-voice"]) == 0
    err = capsys.readouterr().err
    assert "Colab link removed" in err
    assert "Separated on laptop (dsp)" in err


def test_colab_url_refuses_the_notebook_address(capsys):
    url = "https://colab.research.google.com/github/arsha101/stemsplit/blob/main/x.ipynb"
    assert main(["--colab-url", url]) == 2
    assert "gradio.live" in capsys.readouterr().err
