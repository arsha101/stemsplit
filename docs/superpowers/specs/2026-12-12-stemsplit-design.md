# stemsplit — design

Date: 2026-12-12 · Status: approved (choices picked by the owner in conversation)

## Intent

A music source separator that splits a song into stems — **vocals, drums,
bass, other** — using classical signal processing (no AI) by default, built
and published like a normal open-source project. It is for hobbyists who
want karaoke tracks, practice tracks or remix material, and for people who
want to learn how non-AI separation works.

## Goals

- Separate a stereo or mono song (WAV/FLAC/OGG/MP3, other formats through
  ffmpeg) into 4 stems, or into 2 stems — the "Music & voice" mode (vocals + music), requested by the owner mid-build.
- The stems sum back to the original mix (no energy is lost or invented).
- Command line tool `stemsplit`, plus an optional local web page (Gradio).
- Optional AI engine (Demucs), installed only on request
  (`pip install stemsplit[ai]`) and selected with `--engine demucs`.
- Tests, README (install / usage / how it works / limits), LICENSE (MIT),
  CHANGELOG, CONTRIBUTING, examples, CI.

## Non-goals

- Matching AI separation quality with DSP. The README states the limits plainly.
- Real-time / streaming separation, plugins for DAWs, training models.

## Anti-goals

- A default install that pulls in PyTorch (the DSP path must stay light:
  numpy, scipy, soundfile).
- Overstating quality.

## Approaches considered

1. **Classical DSP pipeline (picked).** HPSS for drums, REPET-SIM plus a
   stereo centre cue for vocals, low-pass of the harmonic layer for bass,
   residual for other. Light, explainable, runs anywhere; audible bleed and
   artefacts.
2. **NMF with learned templates.** Factorise the spectrogram into parts and
   cluster them into stems. Needs per-song tuning or training data to assign
   parts to instruments reliably; less predictable for a default.
3. **AI only (Demucs).** Best quality but a 2 GB download and not what the
   owner asked for as the default. Kept as an opt-in engine.

## Design

Package layout: `src/stemsplit/`

- `audio.py` — load (soundfile, ffmpeg fallback), resample, save.
- `stft.py` — STFT / inverse STFT helpers (scipy.signal).
- `dsp/hpss.py` — median-filter HPSS with soft (Wiener-style) masks.
- `dsp/repet.py` — REPET-SIM: per-frame similarity, median of the most
  similar frames gives the repeating (music) model; soft mask.
- `dsp/stereo.py` — centre/side cue: how "panned to centre" each
  time-frequency bin is (0..1).
- `dsp/bands.py` — smooth frequency crossover masks (bass split).
- `separator.py` — combines the masks into stems, normalises them so
  the stem masks sum to 1 per bin, applies them to the complex STFT of each
  channel, inverts. Returns `dict[name -> ndarray]`.
- `engines/` — `dsp` (default) and `demucs` (import on use, clear error
  if not installed).
- `cli.py` — `stemsplit INPUT [-o DIR] [--stems 4|2] [--engine dsp|demucs]
  [--format wav|flac] [--bass-cutoff HZ] ...`.
- `webui.py` — Gradio page (extra `[ui]`), `stemsplit-ui` command.

Stem recipe (as built; masks sum to 1 by construction):

- vocal-likeness V = REPET-SIM foreground × centre cue × vocal band
  (120 Hz–8 kHz). On stereo input, REPET-SIM compares frames using the
  spectrogram with the centred vocal band turned down, so a sung note that
  recurs is not mistaken for repeating backing (builder's call, found while
  measuring: it raised vocal SDR on the demo song from 0.7 dB to ~5 dB).
- percussive P from HPSS above 300 Hz; below 300 Hz, P comes from a
  transient detector (energy burst vs 1 s median), because a kick drum
  covers too few bins for the frequency-direction median. H = 1 − P.
- vocals = V · drums = (1 − V) P · bass = (1 − V) H lowpass(cutoff) ·
  other = (1 − V) H (1 − lowpass). Music & voice mode: vocals = V, music = 1 − V.
- Quality is checked with SDR against a synthetic demo song with known stems
  (`stemsplit.demo`), with per-stem minimums in the tests.

## Constraints

- Windows 11, Python 3.14 (also support 3.10+). ffmpeg is present but not
  required for WAV/FLAC/MP3.
- Owner chose: CLI + Gradio web UI, Demucs as optional extra, repo name
  `stemsplit`, public on GitHub.

## Left to the builder

Exact mask exponents and filter sizes, test design (synthetic signals with
known parts), sample audio (generated, so no copyright issues).
