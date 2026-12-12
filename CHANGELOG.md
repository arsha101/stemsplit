# Changelog

All notable changes to this project are listed here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `Start stemsplit.bat`: double-click launcher for Windows.
- `stemsplit-ui` opens the browser automatically (`--no-browser` to turn it off).

### Changed

- The web page uses blue instead of orange for buttons and selected options.

### Fixed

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
