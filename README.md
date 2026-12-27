# stemsplit

[![CI](https://github.com/arsha101/stemsplit/actions/workflows/ci.yml/badge.svg)](https://github.com/arsha101/stemsplit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: CC BY-ND 4.0](https://img.shields.io/badge/license-CC%20BY--ND%204.0-green)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arsha101/stemsplit/blob/main/notebooks/stemsplit_colab.ipynb)

**Split a song into stems (vocals, drums, bass, other), or into music & voice,
using today's best free AI models (Roformer) on a Google Colab GPU, with
automatic fallback to your own computer.**

stemsplit is a command line tool, a small local web page and a Python library.
It has five engines:

| Engine | Where it runs | Quality |
|---|---|---|
| **auto** (default) | Your Google Colab session's GPU; if Colab is busy, stopped or not set up, **this computer** (best AI, then Demucs, then DSP: whichever is installed and fits in memory) | best |
| **colab** | Only Google Colab, with the same best AI models as roformer | best (fastest) |
| **roformer** | Only this computer: MelBand Roformer Kim FT2 Bleedless for Music & voice, BS-Roformer SW for four stems | best (slower on a laptop) |
| **demucs** | Only this computer: Meta's Demucs `htdemucs` | good, fast |
| **dsp** | This computer, classical signal processing (HPSS, REPET-SIM, stereo cue) | rough: audible bleed and "watery" noise |

The voice model behind **roformer** is built on Kimberley Jensen's MelBand
Roformer, which scores about 12.6 dB on the MUSDB18 benchmark of real songs for
voice, against about 9.9 dB for Demucs (higher is cleaner; 3 dB is roughly half
the leftover bleed), and is trained further to keep music out of the voice. Stems keep the song's original volume and
are saved as lossless 32-bit float WAV, ready for an editing project.

The classical engine is kept because it is tiny, needs no AI, and is a readable
example of how separation works. For music you want to listen to, use the AI.

![The stemsplit web page: choose what to split into, the engine and the quality](docs/images/webui.jpg)

## Features

- **Four stems:** `vocals`, `drums`, `bass`, `other`.
- **Music & voice:** `vocals` and `music`. This gives you a karaoke / instrumental
  track and an a-cappella track.
- **The stems always add back up to the original song.** Nothing is lost; the
  sound is only shared out between the stems.
- Reads WAV, FLAC, OGG and MP3 (and M4A/AAC and more if `ffmpeg` is installed).
  Writes lossless 32-bit float WAV (never clipped) or 24-bit FLAC.
- **Two quality levels:** Normal, and **Maximum** (two passes per model; for
  four stems the voice is taken out first), for the cleanest stems.
- Works on stereo and mono files of any sample rate.
- **Free cloud GPU:** a ready-made [Colab notebook](https://colab.research.google.com/github/arsha101/stemsplit/blob/main/notebooks/stemsplit_colab.ipynb). Paste its link
  into stemsplit once and songs are separated there.
- **Automatic fallback:** if Colab is busy or stopped, songs are separated on
  this computer instead. stemsplit always tells you which one was used.
- **Tidy:** the web page deletes its results after a day, so stems don't fill
  your disk.
- **Optional extras:** a web page (`[ui]`, Gradio) and the AI engines
  (`stemsplit-install-ai`). The core needs only `numpy`, `scipy` and `soundfile`.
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
pip install ".[ui]"      # command line, Python library and the web page
stemsplit-install-ai     # + the AI engines on this computer (PyTorch, Demucs, Roformer)
```

`stemsplit-install-ai` installs the NVIDIA GPU build of PyTorch when it finds an
NVIDIA card (otherwise the standard build; about 2 GB either way), then Demucs
and `audio-separator`, which runs the Roformer models. The first separation
downloads the model you need (0.7–0.9 GB) into `~/.stemsplit/models`. pip may
warn that audio-separator wants `diffq` or an older `beartype`: that is expected
(see `src/stemsplit/install_ai.py`). Without the AI engines, stemsplit still works
with Colab or the classical `dsp` engine.

Or install straight from GitHub without cloning:

```bash
pip install "stemsplit @ git+https://github.com/arsha101/stemsplit.git"
```

## Use a Google Colab GPU (recommended)

1. Open the notebook: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arsha101/stemsplit/blob/main/notebooks/stemsplit_colab.ipynb)
2. Click **Runtime → Run all**. Sign in with Google if asked and click **Run anyway**.
3. After 2–3 minutes the last cell prints a link like `https://xxxxxxxx.gradio.live`.
   Copy **that** link, not the address of the Colab notebook page itself
   (`colab.research.google.com/...`): stemsplit refuses that one.
4. Give that link to stemsplit on your computer, **once per Colab session**:
   - web page: open **Google Colab (free GPU)**, paste it, press **Save link**, or
   - command line: `stemsplit --colab-url https://xxxxxxxx.gradio.live`
5. Separate songs as usual with the **Auto** engine. Keep the Colab tab open.

You can also just open the `gradio.live` link in any browser and use stemsplit
right there, with nothing installed locally.

**When does Auto use this computer instead?** When no Colab link is saved, the
link no longer answers (the Colab session ended), another song is already
waiting in the Colab queue, Colab could not give you a GPU (the notebook then
stops on purpose), or anything fails there. Free Colab sessions end after a
while of inactivity: run the notebook again and save the new link.

**Privacy:** with the Auto or Colab engine your song is uploaded to your own
Colab session. Use `--engine roformer`, `demucs` or `dsp` to keep everything on
this computer.

**Colab Pro:** open the notebook while signed in to your Pro account (check the
picture at the top right of Colab), then choose a faster GPU before *Run all*:
**Runtime → Change runtime type → L4 or A100**. The Roformer models are large,
so a fast GPU makes a big difference.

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
stemsplit song.mp3 -Q max                    # Maximum quality (slower, cleanest)
stemsplit song.mp3 --engine roformer         # best AI, on this computer only
stemsplit song.mp3 --engine demucs           # quick AI on this computer (lower quality)
stemsplit song.mp3 --engine dsp              # classical, no AI (rough)
stemsplit --colab-url ""                     # forget the saved Colab link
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
**Vocals, drums, bass, other** or **Music & voice**, the engine (Auto is best)
and the quality (Normal or Maximum), and press **Separate**.
You can play each stem in the page and download them all. With the Auto or
Colab engine the song is separated on your Colab session; otherwise everything
runs on your own computer.

**Download the stems you want to keep.** The page keeps uploads and results in
its own folder (`stemsplit` inside your temp folder) and deletes anything older
than a day, each time it starts and after each separation, so lossless stems
(about 250 MB per song) don't fill your disk. Result folders left by older
stemsplit versions are cleaned up the same way. `stemsplit-ui --keep-hours 72`
keeps them longer; `--keep-hours 0` keeps everything.

**Keep the window where stemsplit is running open while you use the page.**
Closing it stops stemsplit, and the page then shows "Connection errored out".
Starting stemsplit again while it's already running just opens the page.

**On Windows you can simply double-click `Start stemsplit.bat`** in the project
folder. You can also make a desktop shortcut to it: right-click it, then
*Send to → Desktop (create shortcut)*.

Options: `stemsplit-ui --port 8000` (another port), `--no-browser` (don't
open the browser), `--keep-hours H` (how long results are kept).

### Python

```python
from stemsplit.audio import load_audio, save_audio
from stemsplit.engines import get_engine

audio, sr = load_audio("song.mp3")  # (channels, samples) float32
engine = get_engine("auto", quality="normal")  # or "roformer", "demucs", "dsp"; quality "max"
stems = engine.separate(audio, sr, stems=2)  # {"vocals": ..., "music": ...}
for name, stem in stems.items():
    save_audio(f"out/{name}", stem, sr)
```

The classical engine on its own is `stemsplit.separator.separate(audio, sr, stems=4)`.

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

## Quality of the classical (DSP) engine: be honest

Classical DSP cannot match modern AI models. On real songs it often sounds
poor: each stem is full of flickering scraps of the other instruments ("musical
noise"), because the method only follows rough clues (does it repeat? is it in
the centre? is it a sudden hit?) and real mixes break those clues all the time.
Expect:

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

The synthetic demo song is built to fit those clues, which is why its scores
look better than real music sounds. **Use the AI engines (auto, colab, roformer,
demucs) for real songs**; use `dsp` to learn how separation works, or when nothing else
can run.

## The AI engines on this computer

```bash
stemsplit-install-ai                              # once
stemsplit song.mp3 --engine roformer              # best quality
stemsplit song.mp3 --engine roformer --mode music-voice
stemsplit song.mp3 --engine demucs                # faster, lower quality
```

**roformer** runs community models through
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator):

- Music & voice: **MelBand Roformer Kim FT2 Bleedless** by unwa, Kimberley
  Jensen's MelBand Roformer trained further to keep music out of the voice. It
  was picked by ear on real songs over the original Kim model, a "fuller voice"
  model (becruily) and a de-reverbed voice. `music` is the song minus the voice,
  so the two add up to the original exactly.
- Four stems: **BS-Roformer SW** by jarredou, a six-part model; its guitar and
  piano parts are added to `other`.

Only these two models are kept in `~/.stemsplit/models` (about 1.6 GB together).

stemsplit switches off audio-separator's automatic volume changes, so every
stem keeps its real level. On a GPU the models run in half precision to fit
small laptop cards (4 GB works); if the GPU runs out of memory, Auto moves on to
Demucs.

### Maximum quality

Choose **Quality: Maximum** on the web page, or add `--quality max`
(`-Q max`) on the command line, when the cleanest stems matter more than time.
It works with the Auto, Colab and roformer engines:

- **Each model runs twice:** once on the song and once with left and right
  swapped (then swapped back), and the two results are averaged. The runs make
  slightly different small mistakes, so averaging cancels some of them out.
- **Voice first, then the rest (four stems).** The voice model's voice is taken out
  first, and BS-Roformer SW splits only the music into drums, bass and other.
  Less voice leaks into the other stems. Anything it still calls voice is left
  in `other`, so the four stems still add up to the song.

It takes about **1.5 times as long** as Normal for Music & voice and about 2-3
times for four stems (about 4-6 minutes for a 3-minute song on a 4 GB laptop
GPU). Blending in a second voice model (BS-Roformer) was tried and dropped: it
brought some music back into the voice. After updating stemsplit, run the Colab
notebook again so Colab understands the setting.

**demucs** uses Meta's open-source [Demucs](https://github.com/adefossez/demucs)
(`htdemucs` model, about 80 MB). It gives the same result on every run.

Both use an NVIDIA GPU automatically when PyTorch's GPU build is installed; on a
CPU they are much slower. If they aren't installed, stemsplit tells you how to
install them instead of crashing, and Auto falls back to the next engine.

**Your songs matter too.** These models learned from pop and rock songs. On
cinematic or orchestral music (trailer hits, booms, risers) they are still
much better than DSP, but no model splits those perfectly into drums, bass and
other.

## Speed

Measured on a laptop with an NVIDIA RTX 3050 Laptop GPU (4 GB):

| Engine | 3-minute song | Notes |
|---|---:|---|
| roformer, Music & voice, laptop GPU | about 2.5 min | Kim FT2 Bleedless; about 2.4 GB of GPU memory (half precision) |
| roformer, 4 stems, laptop GPU | about 1 min | BS-Roformer SW; about 1.7 GB of GPU memory |
| roformer, Maximum quality, laptop GPU | about 1.5-3x Normal | two passes per model, one at a time (same GPU memory) |
| demucs on the laptop GPU | about 10 s | uses about 0.6 GB of GPU memory; the first run also downloads the model (about 30 s) |
| colab | separation time on Colab's GPU + upload/download time | Colab's GPUs (T4, and L4/A100 with Pro) are faster than a laptop GPU for the Roformer models; uploading and downloading a 3-minute song adds some time |
| dsp | about 53 s | CPU only |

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
  engines/          auto/colab (remote.py), roformer, demucs, dsp
  install_ai.py     the `stemsplit-install-ai` command
  cleanup.py        where the web page keeps results, and deleting old ones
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

© 2026 arsha101. Shared under [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/). The full text is in [LICENSE](LICENSE).

- **You can** use stemsplit for anything, including paid work.
- **You can** share it, if you keep the copyright note, give credit and link to the license.
- **You can't** share a changed version of it.

The AI models and libraries it uses have their own licenses. Please only separate music you have the right to use.

## References

- D. Fitzgerald, "Harmonic/Percussive Separation using Median Filtering", DAFx 2010.
- Z. Rafii and B. Pardo, "Music/Voice Separation using the Similarity Matrix", ISMIR 2012.
- A. Défossez et al., "Hybrid Transformers for Music Source Separation" (Demucs v4), ICASSP 2023.
- W.-T. Lu et al., "Music Source Separation with Band-Split RoPE Transformer" (BS-RoFormer), ICASSP 2024.
- J.-C. Wang et al., "Mel-Band RoFormer for Music Source Separation", ISMIR 2023 LBD.
