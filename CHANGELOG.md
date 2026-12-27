# Changelog

All notable changes to this project are listed here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- License changed from MIT to CC BY-ND 4.0. Versions up to 0.2.0 were released
  under MIT.

## [0.2.0] - 2026-12-13

### Changed

- Music & voice now uses **MelBand Roformer Kim FT2 Bleedless** (unwa), picked
  by ear on real songs: less music left in the voice than the original Kim model.

### Added

- **Maximum quality** (`--quality max`, or Quality: Maximum on the web page):
  each model runs on the song and its left/right mirror and the two are
  averaged; for four stems the voice is taken out first and only the music is
  split into drums, bass and other. About 1.5-3x slower than Normal.
  Works on Colab, which now waits up to an hour for a song.
- The web page cleans up after itself: uploads and results live in a
  `stemsplit` folder inside the temp folder and are deleted after 24 hours
  (`--keep-hours`), along with result folders left by older versions.
- **Best-quality AI engine `roformer`**, now used by Auto and on Colab:
  MelBand Roformer (Kimberley Jensen) for Music & voice and BS-Roformer SW
  (jarredou) for four stems, run with audio-separator. Much cleaner than Demucs,
  especially for voice. Auto tries Colab, then this computer's Roformer, Demucs
  and DSP in that order.
- `stemsplit-install-ai`: one command to install PyTorch (GPU build when an
  NVIDIA card is found), Demucs and audio-separator, including on Python 3.14.
- The Colab notebook installs the new engine, downloads both models up front
  and explains how to pick a faster GPU with Colab Pro.
- **AI by default:** new `auto` engine (now the default) separates with Demucs
  on your Google Colab session's GPU, and falls back to this computer (Demucs,
  then classical DSP) when Colab is busy, stopped or not set up. It reports
  where each song was separated.
- `colab` engine and a ready-made Colab notebook (`notebooks/stemsplit_colab.ipynb`)
  that refuses to start without a GPU, so the laptop is used instead.
- Colab link box in the web page and `--colab-url` on the command line; the link
  is remembered in `~/.stemsplit/config.json`.
- `/separate` API endpoint on the web page, used when it runs on Colab.
- `Start stemsplit.bat`: double-click launcher for Windows.
- `stemsplit-ui` opens the browser automatically (`--no-browser` to turn it off).

### Changed

- WAV stems are now saved as 32-bit float: lossless, and loud peaks are kept
  instead of being cut off (FLAC stays 24-bit).
- Demucs gives the same result on every run (it used a random shift before, so
  two runs of the same song, e.g. on Colab and on the laptop, sounded different).
- The default engine is now `auto` (AI) instead of `dsp`: the classical engine
  sounds poor on real songs.
- The web page uses blue instead of orange for buttons and selected options.

### Fixed

- Songs louder than full scale lost their peaks when sent to Colab; they are
  now turned down for the trip and back up afterwards.
- The Colab notebook failed with `unrecognized arguments: --debug`: `stemsplit-ui`
  now has a `--debug` option, and the notebook always installs the newest stemsplit.
- Pasting the Colab notebook's own address instead of its `gradio.live` link is
  refused with an explanation, and Auto ignores such a saved link.
- Starting `stemsplit-ui` while it is already running now opens the existing
  page instead of crashing with "Cannot find empty port". If another program
  uses the port, a free port is picked.

## [0.1.0] - 2026-12-12

### Added

- Classical DSP separator into four stems (vocals, drums, bass, other).
- **Music & voice** mode: two stems, vocals and music.
- Building blocks: STFT, HPSS, a kick-drum transient detector, REPET-SIM with
  backing-based similarity, a stereo centre cue, and smooth band masks.
- `stemsplit` command line tool: several inputs, WAV/FLAC output, bass cutoff,
  `--make-demo`.
- `stemsplit-ui` local web page (optional `[ui]` extra, Gradio).
- Optional Demucs AI engine (`[ai]` extra, `--engine demucs`).
- Synthetic, copyright-free demo song with known stems, and an SDR metric.
- Tests, including per-stem quality guards, and GitHub Actions CI on Linux
  and Windows.
