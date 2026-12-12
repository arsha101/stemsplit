# stemsplit

[![CI](https://github.com/arsha101/stemsplit/actions/workflows/ci.yml/badge.svg)](https://github.com/arsha101/stemsplit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Split a song into stems (vocals, drums, bass, other), or into music & voice,
with classical signal processing. No AI is needed.**

stemsplit is a command line tool, a small local web page and a Python library.
The default engine uses well-known signal processing methods (HPSS, REPET-SIM
and a stereo centre cue), so it installs in seconds, runs on any computer, and
you can read exactly how it works. If you want cleaner results, an optional AI
engine (Demucs) can be switched on.

![The stemsplit web page in Music & voice mode](docs/images/webui.jpg)

## Features

- **Four stems:** `vocals`, `drums`, `bass`, `other`.
- **Music & voice:** `vocals` and `music`. This gives you a karaoke / instrumental
  track and an a-cappella track.
- **The stems always add back up to the original song.** Nothing is lost; the
  sound is only shared out between the stems.
- Reads WAV, FLAC, OGG and MP3 (and M4A/AAC and more if `ffmpeg` is installed).
  Writes 24-bit WAV or FLAC.
- Works on stereo and mono files of any sample rate.
- **Light by default:** needs only `numpy`, `scipy` and `soundfile`.
- **Optional extras:** a web page (`[ui]`, Gradio) and an AI engine (`[ai]`, Demucs).
- A built-in, copyright-free **demo song** with known stems, so you can try it
  and *measure* the quality without a music file.

## Install

You need **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/)).

```bash
# 1. Get the code
git clone https://github.com/arsha101/stemsplit.git
cd stemsplit

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 3. Install
pip install .            # command line + Python library (light)
pip install ".[ui]"      # + the web page
pip install ".[ai]"      # + the Demucs AI engine (large: PyTorch, ~2 GB)
```

Or install straight from GitHub without cloning:

```bash
pip install "stemsplit @ git+https://github.com/arsha101/stemsplit.git"
```

## Quick start

```bash
stemsplit --make-demo demo.wav       # make a test song (or use your own file)
stemsplit demo.wav                   # -> separated/demo/vocals.wav, drums.wav, bass.wav, other.wav
```

### Music & voice (karaoke)

```bash
stemsplit song.mp3 --mode music-voice
# -> separated/song/vocals.wav   (the voice)
# -> separated/song/music.wav    (everything except the voice)
```

### More options

```bash
stemsplit song1.mp3 song2.flac -o my_stems   # several songs, custom output folder
stemsplit song.mp3 --format flac             # FLAC instead of WAV
stemsplit song.mp3 --bass-cutoff 150         # bass stem only up to 150 Hz
stemsplit song.mp3 --engine demucs           # AI engine (needs the [ai] extra)
stemsplit song.mp3 -q                        # quiet: print only output paths
stemsplit --help                             # all options
```

You can also run it as `python -m stemsplit ...`.

### Web page

```bash
pip install ".[ui]"
stemsplit-ui
```

Your browser opens <http://127.0.0.1:7860> by itself. Upload a song, choose
**Vocals, drums, bass, other** or **Music & voice**, and press **Separate**.
You can play each stem in the page and download them all. Everything runs on
your own computer.

**Keep the window where stemsplit is running open while you use the page.**
Closing it stops stemsplit, and the page then shows "Connection errored out".
Starting stemsplit again while it's already running just opens the page.

**On Windows you can simply double-click `Start stemsplit.bat`** in the project
folder. You can also make a desktop shortcut to it: right-click it, then
*Send to → Desktop (create shortcut)*.

Options: `stemsplit-ui --port 8000` (another port), `--no-browser` (don't
open the browser).

### Python

```python
from stemsplit.audio import load_audio, save_audio
from stemsplit.separator import separate

audio, sr = load_audio("song.mp3")  # (channels, samples) float32
stems = separate(audio, sr, stems=2)  # {"vocals": ..., "music": ...}
for name, stem in stems.items():
    save_audio(f"out/{name}", stem, sr)
```

More examples are in [`examples/`](examples/).

## How it works

Every method works on a **spectrogram**: the song cut into short overlapping
slices (about 46 ms), with the frequencies of each slice measured. That gives a
picture of the song: time goes left to right and pitch goes bottom to top. To
separate, stemsplit builds a **mask** for each stem: a number between 0 and 1
for every point in that picture, saying how much of the sound there belongs to
the stem. It then multiplies the picture by the mask and turns the result back
into sound.

```mermaid
flowchart LR
    A[Song] --> B[Spectrogram]
    B --> C["REPET-SIM<br/>what does not repeat?"]
    B --> D["Stereo centre cue<br/>what is in the middle?"]
    B --> E["HPSS + kick detector<br/>steady or hit?"]
    C --> V["Vocal mask =<br/>not repeating × centred × 120 Hz–8 kHz"]
    D --> V
    V --> S1[vocals]
    V -->|everything else| R[rest]
    E --> R
    R -->|hits| S2[drums]
    R -->|steady, below 200 Hz| S3[bass]
    R -->|steady, above 200 Hz| S4[other]
```

| Step | Idea in one sentence | Reference |
|---|---|---|
| **REPET-SIM** | The backing music repeats (same chords, same beat), the lead voice does not. For each moment, the median of the most similar moments elsewhere in the song keeps what repeats and drops the voice. | Rafii & Pardo, 2012 |
| **Stereo centre cue** | Lead vocals are usually mixed in the middle (same in left and right); many instruments are panned to the sides. | the classic "karaoke" trick, used as a soft mask |
| **HPSS** | On a spectrogram, held notes are horizontal lines and drum hits are vertical lines; median filters along time and along frequency separate them. | Fitzgerald, 2010 |
| **Kick detector** | In the bass range a kick drum covers only a few frequencies, so it is found by its sudden burst above the one-second average instead. | stemsplit |
| **Band split** | Steady sound below the bass cutoff (default 200 Hz) is bass; above it is "other". Smooth crossovers avoid harsh edges. | standard crossover |

One trick that made a big difference: on stereo songs, REPET-SIM looks for
repeats in the **backing**, with the centred voice turned down. Otherwise a
note sung twice would look like "repeating music" and be kept out of the
vocals. On the demo song this raised the vocal score from 0.7 dB to about 5 dB.

The masks always add up to exactly 1, which is why the stems always add up to
the original song.

## Quality: be honest

Classical DSP cannot match modern AI models. Expect:

- **Bleed:** some hi-hat in the vocals, some voice in "other".
- **"Watery" artefacts** (musical noise) in quiet stems.
- **Assumptions that can fail:** a voice panned to one side, very repetitive
  vocals, a bass line that jumps around (parts of it may land in drums), or
  heavy reverb.

Measured on the built-in demo song with `python examples/separate_demo.py`
(SDR, signal-to-distortion ratio: higher is better; 0 dB is no better than
silence):

| Stem | stemsplit DSP | Doing nothing (whole song) |
|---|---:|---:|
| vocals | 4.4 dB | −7.2 dB |
| drums | 6.0 dB | −6.5 dB |
| bass | 10.3 dB | 1.4 dB |
| other | 0.0 dB | −12.2 dB |
| music (Music & voice mode) | 11.5 dB | 7.2 dB |

The demo song is synthetic and cleanly produced, so real songs will score lower.
For comparison, the Demucs v4 paper reports about 9 dB average SDR on
MUSDB18-HQ, a benchmark of *real* songs (a harder test than this demo song).

**Good uses:** karaoke or practice tracks, hearing a part more clearly,
remix experiments, and learning how separation works.
**For release-quality stems**, use the AI engine.

## The optional AI engine (Demucs)

```bash
pip install ".[ai]"
stemsplit song.mp3 --engine demucs
stemsplit song.mp3 --engine demucs --mode music-voice
```

This uses Meta's open-source [Demucs](https://github.com/adefossez/demucs)
(`htdemucs` model). The first run downloads the model weights (about 80 MB).
It works without a GPU, but is slow on a CPU: expect a few minutes per song.
If it isn't installed, stemsplit tells you how to install it instead of
crashing.

## Speed

The DSP engine takes about **53 seconds for a 3-minute song** (44.1 kHz
stereo) on an ordinary laptop CPU and needs about 1.7 GB of memory at its peak
(roughly 10 MB per second of audio), so very long recordings are best cut up first. Music
& voice mode is faster, because it skips the drum and bass steps.

## Tuning (Python)

All knobs are in `stemsplit.separator.Settings`:

| Setting | Default | What it does |
|---|---|---|
| `bass_cutoff` | 200 Hz | Highest frequency of the bass stem |
| `vocal_low`, `vocal_high` | 120 Hz, 8 kHz | Frequency range where vocals are searched |
| `repet_margin` | 0.5 | Lower puts more sound into vocals (more bleed); higher is stricter |
| `centre_width` | 0.5 | How far from the centre a voice may be panned |
| `hpss_harmonic_bias` | 1.0 | Above 1, only clearly percussive sound goes to drums |
| `kick_crossover` | 300 Hz | Below this, drums are found with the kick detector |
| `n_fft`, `hop` | auto | Spectrogram resolution |

```python
separate(audio, sr, repet_margin=0.3, bass_cutoff=150)
```

## Project layout

```
src/stemsplit/
  audio.py          load / resample / save audio
  stft.py           spectrogram and back
  dsp/              the separation methods (masks)
    hpss.py         harmonic/percussive + kick detector
    repet.py        REPET-SIM
    stereo.py       centre cue
    bands.py        frequency crossovers
    masks.py        soft-mask helper
  separator.py      combines masks into stems
  engines/          dsp (default) and demucs (optional)
  cli.py            the `stemsplit` command
  webui.py          the `stemsplit-ui` web page
  demo.py           synthetic demo song with known stems
  metrics.py        SDR quality score
tests/              pytest suite
examples/           runnable scripts
docs/               design notes and images
```

## Development

```bash
pip install -e ".[dev,ui]"
pytest                 # run the tests
ruff check .           # lint
ruff format .          # format
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE). Please only separate music you have the right to use.

## References

- D. Fitzgerald, "Harmonic/Percussive Separation using Median Filtering", DAFx 2010.
- Z. Rafii and B. Pardo, "Music/Voice Separation using the Similarity Matrix", ISMIR 2012.
- A. Défossez et al., "Hybrid Transformers for Music Source Separation" (Demucs v4), ICASSP 2023.
