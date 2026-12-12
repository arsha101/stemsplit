# stemsplit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pip-installable Python package that splits songs into vocals/drums/bass/other with classical DSP, with a CLI, an optional Gradio page and an optional Demucs engine.

**Architecture:** Every DSP method produces soft time-frequency masks (0..1) from a magnitude spectrogram. `separator.py` combines them into one mask per stem, normalises them to sum to 1, and applies them to each channel's complex STFT, so stems always sum back to the mix. Engines (`dsp`, `demucs`) share one interface; the CLI and web UI call engines only.

**Tech Stack:** Python ≥3.10, numpy, scipy, soundfile; pytest; ruff; optional gradio, demucs/torch.

**Spec:** `docs/superpowers/specs/2026-12-12-stemsplit-design.md`

## Global Constraints

- Default install deps only: `numpy`, `scipy`, `soundfile`. Extras: `ui = [gradio]`, `ai = [demucs]`.
- Stem names: 4-stem `vocals, drums, bass, other`; 2-stem "Music & voice" mode `vocals, music`.
- Audio arrays are `float32`, shape `(channels, samples)` everywhere inside the package.
- Default STFT: `n_fft=2048`, `hop=512`, Hann window; default bass cutoff 200 Hz.
- License MIT; src layout; console scripts `stemsplit` and `stemsplit-ui`.

## Review Focus

- Mono input (1 channel): centre cue must fall back to all-ones, no crash. → test in Task 4.
- Very short input (shorter than `n_fft`): pad, output length equals input length. → test in Task 4.
- Silent input (all zeros): no division-by-zero NaNs in masks. → test in Task 4.
- Different sample rates (e.g. 22050, 48000): output written at input rate. → test in Task 2.
- Output dir that does not exist yet: created. → test in Task 5.

---

### Task 1: Scaffold (pyproject, layout, tooling)

**Files:** Create `pyproject.toml`, `src/stemsplit/__init__.py`, `.gitignore`, `LICENSE`, `tests/test_import.py`.
- [ ] Test: `import stemsplit; assert stemsplit.__version__ == "0.1.0"`.
- [ ] Create venv `.venv`, `pip install -e .[dev]`, run pytest → PASS. Commit `chore: scaffold project`.

### Task 2: Audio I/O

**Files:** `src/stemsplit/audio.py`, `tests/test_audio.py`.
**Produces:** `load_audio(path, sr: int | None = None) -> tuple[np.ndarray, int]`, `save_audio(path, audio, sr, fmt="wav") -> Path`.
- [ ] Tests: WAV round-trip at 22050 and 48000 keeps rate and shape; mono file loads as `(1, n)`; unknown path raises `FileNotFoundError`.
- [ ] Implement with soundfile; fall back to `ffmpeg -i ... -f f32le` via subprocess when soundfile fails; resample with `scipy.signal.resample_poly`. Commit `feat: audio loading and saving`.

### Task 3: STFT and DSP masks

**Files:** `src/stemsplit/stft.py`, `src/stemsplit/dsp/{__init__,hpss,repet,stereo,bands}.py`, `tests/test_dsp.py`.
**Produces:**
- `stft(x: (C,N)) -> (C,F,T) complex`, `istft(X, length) -> (C,N)`
- `hpss_masks(mag: (F,T), kernel_harm=17, kernel_perc=17, power=2.0) -> (H, P)`
- `repet_sim_mask(mag, sr, hop, k=20, min_dist_s=1.0, power=2.0) -> foreground mask (F,T)`
- `centre_mask(X: (C,F,T), width=0.4) -> (F,T)` (ones for mono)
- `lowpass_mask(freqs, cutoff, slope_hz=40) -> (F,1)`, `bandpass_mask(freqs, low, high)`
- [ ] Tests: stft→istft reconstructs signal (max err < 1e-4); HPSS on sine+clicks puts >80 % of sine energy in H and >60 % of click energy in P; H+P == 1; centre mask ≈1 for identical L/R and ≈0 for L-only; lowpass ≈1 at 50 Hz, ≈0 at 1 kHz.
- [ ] Implement (median filters via `scipy.ndimage.median_filter`; REPET-SIM uses cosine similarity of frames, top-k frames at least `min_dist_s` apart, median → repeating model, `min(model, mag)`, soft mask). Commit per module group: `feat: STFT helpers`, `feat: HPSS`, `feat: REPET-SIM and stereo centre cue`.

### Task 4: Separator

**Files:** `src/stemsplit/separator.py`, `tests/test_separator.py`.
**Produces:** `separate(audio, sr, stems=4, bass_cutoff=200.0, progress=None) -> dict[str, np.ndarray]`.
- [ ] Tests: sum of stems equals input (atol 1e-3); keys match stem names for 4 and 2; mono, 1000-sample, and all-zero inputs work with no NaN and correct length; synthetic mix (centred vocal-like vibrato tone + side-panned chord loop + kick at 50 Hz + clicks) puts the most kick energy in `bass`/`drums` and most click energy in `drums`.
- [ ] Implement the stem recipe from the spec. Commit `feat: combine masks into stems`.

### Task 5: Engines + CLI

**Files:** `src/stemsplit/engines/{__init__,dsp,demucs_engine}.py`, `src/stemsplit/cli.py`, `src/stemsplit/__main__.py`, `tests/test_cli.py`.
**Produces:** `get_engine(name) -> Engine` with `.separate(audio, sr, stems) -> dict`; `main(argv=None) -> int`.
- [ ] Tests: `main([wav, "-o", tmp/"new/dir"])` returns 0 and writes `<song>/vocals.wav` etc.; `--stems 2` writes 2 files; `--engine demucs` without demucs installed exits 2 with a message containing `pip install "stemsplit[ai]"`; missing input exits 2.
- [ ] Commit `feat: engine registry and command line interface`, then `feat: optional Demucs engine`.

### Task 6: Web UI

**Files:** `src/stemsplit/webui.py`, `tests/test_webui.py`.
- [ ] Test: `build_app()` raises an ImportError with install hint when gradio missing (skip if installed); `run_separation(path, ...)` helper returns list of file paths (no gradio needed).
- [ ] Commit `feat: Gradio web page`.

### Task 7: Examples, docs, CI

**Files:** `examples/make_demo_song.py`, `examples/separate_demo.py`, `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `.github/workflows/ci.yml`.
- [ ] Demo song generator (synthetic, copyright-free) runs; CLI separates it end-to-end.
- [ ] README: what/why, install, usage, how it works (with diagram), honest limits, AI mode, web UI, development. Commits `docs: …`, `ci: …`.

### Task 8: Publish

- [ ] `gh auth status` OK → `gh repo create stemsplit --public --source . --push`; push after each later commit; tag `v0.1.0`.
