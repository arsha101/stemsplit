"""stemsplit removes its own old results, and nothing else."""

import os
import time
from pathlib import Path

from stemsplit import cleanup

DAY = 24 * 3600


def _make(path, size=1000, age_hours=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    old = time.time() - age_hours * 3600
    os.utime(path, (old, old))
    for parent in (path.parent, path.parent.parent):
        if parent.exists():
            os.utime(parent, (old, old))
    return path


def test_results_go_into_stemsplits_own_folder():
    folder = cleanup.new_result_folder()
    assert folder.parent == cleanup.results_dir()
    assert cleanup.results_dir().parent == cleanup.system_temp() / "stemsplit"


def test_old_results_and_uploads_are_deleted_new_ones_kept():
    old_result = _make(cleanup.results_dir() / "song-old" / "vocals.wav", 3000, age_hours=30)
    new_result = _make(cleanup.results_dir() / "song-new" / "vocals.wav", age_hours=1)
    old_upload = _make(cleanup.uploads_dir() / "abc123" / "song.mp3", 2000, age_hours=48)
    removed, freed = cleanup.clean_old(keep_hours=24)
    assert removed == 2 and freed == 5000
    assert not old_result.parent.exists() and not old_upload.parent.exists()
    assert new_result.exists()


def test_folders_from_older_versions_are_cleaned_but_nothing_else():
    temp = cleanup.system_temp()
    legacy = _make(temp / "stemsplit-ab12cd_3" / "song" / "drums.wav", age_hours=40)
    legacy_api = _make(temp / "stemsplit-api-zz99yy88" / "song" / "drums.flac", age_hours=40)
    other_app = _make(temp / "gradio" / "hash" / "song.mp3", age_hours=400)
    lookalike = _make(temp / "stemsplit-my-notes" / "notes.txt", age_hours=400)
    loose_file = _make(temp / "stemsplit-12345678.txt", age_hours=400)
    cleanup.clean_old(keep_hours=24)
    assert not legacy.exists() and not legacy_api.exists()
    assert other_app.exists() and lookalike.exists() and loose_file.exists()


def test_a_folder_still_being_written_is_kept():
    folder = cleanup.results_dir() / "song-busy"
    _make(folder / "vocals.wav", age_hours=30)
    (folder / "music.wav").write_bytes(b"new")  # just added
    cleanup.clean_old(keep_hours=24)
    assert folder.exists()


def test_zero_hours_keeps_everything():
    old = _make(cleanup.results_dir() / "song-old" / "vocals.wav", age_hours=1000)
    assert cleanup.clean_old(keep_hours=0) == (0, 0)
    assert old.exists()


def test_web_page_uses_its_own_folder_and_cleans_at_start(monkeypatch, capsys):
    from stemsplit import webui

    # main() sets GRADIO_TEMP_DIR; make sure the test puts back the original afterwards.
    monkeypatch.setenv("GRADIO_TEMP_DIR", "placeholder")
    monkeypatch.delenv("GRADIO_TEMP_DIR")
    old = _make(cleanup.results_dir() / "song-old" / "vocals.wav", 5_000_000, age_hours=30)

    class FakeApp:
        def launch(self, **kwargs):
            pass

    monkeypatch.setattr(webui, "build_app", lambda: FakeApp())
    monkeypatch.setattr(webui, "is_stemsplit_running", lambda *a, **k: False)
    monkeypatch.setattr(webui, "_port_is_free", lambda *a, **k: True)
    assert webui.main(["--no-browser", "--port", "7999"]) == 0
    assert os.environ["GRADIO_TEMP_DIR"] == str(cleanup.uploads_dir())
    assert not old.exists()
    assert "freeing 5 MB" in capsys.readouterr().out


def test_keep_hours_option(monkeypatch):
    from stemsplit import webui

    args = webui.build_parser().parse_args(["--keep-hours", "0"])
    assert args.keep_hours == 0
    assert webui.build_parser().parse_args([]).keep_hours == 24


def test_api_results_are_stored_in_stemsplits_folder(tmp_path):
    from stemsplit.audio import save_audio
    from stemsplit.demo import make_demo_song
    from stemsplit.webui import api_separate

    mix, _ = make_demo_song(sr=22050, seconds=2.0)
    song = save_audio(tmp_path / "song.wav", mix, 22050)
    paths = api_separate(str(song), 2, "dsp")
    assert all(cleanup.results_dir() in Path(p).parents for p in paths)
