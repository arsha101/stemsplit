"""A small synthetic, copyright-free song with known stems.

Used by the tests, the examples and ``stemsplit demo``, so anyone can try the
separator (and measure it, because the true stems are known) without needing a
music file. It is deliberately "produced" like a pop song: the bass, kick and
voice are in the centre, the chords are panned to the sides, and the backing
repeats every two bars while the melody does not.
"""

from __future__ import annotations

import numpy as np

STEM_NAMES = ("vocals", "drums", "bass", "other")

_BPM = 120
_BEAT = 60.0 / _BPM
# Two-bar chord loop (A minor, F, C, G), two beats per chord: (root Hz, triad Hz)
_CHORDS = [
    (55.00, (220.00, 261.63, 329.63)),
    (43.65, (174.61, 220.00, 261.63)),
    (65.41, (261.63, 329.63, 392.00)),
    (49.00, (196.00, 246.94, 293.66)),
]
_SCALE = np.array([220.00, 246.94, 261.63, 293.66, 329.63, 392.00, 440.00, 523.25])


def _env(n: int, sr: int, attack: float, release: float) -> np.ndarray:
    t = np.arange(n) / sr
    env = np.minimum(1.0, t / max(attack, 1e-4))
    tail = (n - 1) / sr - t
    return env * np.minimum(1.0, tail / max(release, 1e-4))


def _add(track: np.ndarray, start: int, sound: np.ndarray) -> None:
    end = min(track.shape[-1], start + sound.shape[-1])
    if start < end:
        track[..., start:end] += sound[..., : end - start]


def _pan(mono: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power pan: -1 = left, 0 = centre, +1 = right."""
    angle = (pan + 1.0) * np.pi / 4
    return np.stack([np.cos(angle) * mono, np.sin(angle) * mono]) * np.sqrt(2)


def _harmonic_tone(freq: np.ndarray, sr: int, n_harm: int, tilt: float) -> np.ndarray:
    phase = 2 * np.pi * np.cumsum(freq) / sr
    out = np.zeros_like(phase)
    for h in range(1, n_harm + 1):
        out += np.sin(h * phase) / h**tilt
    return out


def make_demo_song(
    sr: int = 44100, seconds: float = 16.0, seed: int = 0
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return ``(mix, stems)``: stereo float32 arrays shaped ``(2, samples)``.

    ``stems`` has the keys ``vocals``, ``drums``, ``bass`` and ``other`` and
    they add up exactly to ``mix``.
    """
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    stems = {name: np.zeros((2, n)) for name in STEM_NAMES}
    beat = int(round(_BEAT * sr))
    n_beats = int(np.ceil(n / beat))

    # Drums: kick on 1 and 3, snare on 2 and 4, hi-hat on every eighth note.
    kick_len = int(0.25 * sr)
    tk = np.arange(kick_len) / sr
    kick = np.sin(2 * np.pi * np.cumsum(50 + 90 * np.exp(-tk * 30)) / sr) * np.exp(-tk * 14)
    snare_len = int(0.18 * sr)
    ts = np.arange(snare_len) / sr
    hat_len = int(0.04 * sr)
    th = np.arange(hat_len) / sr
    for b in range(n_beats):
        start = b * beat
        if b % 2 == 0:
            _add(stems["drums"], start, _pan(0.9 * kick, 0.0))
        else:
            body = np.sin(2 * np.pi * 190 * ts) * np.exp(-ts * 30)
            noise = rng.standard_normal(snare_len) * np.exp(-ts * 22)
            _add(stems["drums"], start, _pan(0.35 * body + 0.25 * noise, 0.1))
        for half in (0, beat // 2):
            hat = np.diff(rng.standard_normal(hat_len + 1)) * np.exp(-th * 90)
            _add(stems["drums"], start + half, _pan(0.08 * hat, 0.4))

    # Bass and chords follow the two-bar loop.
    chord_len = 2 * beat
    for i, c in enumerate(range(0, n, chord_len)):
        root, triad = _CHORDS[i % len(_CHORDS)]
        m = min(chord_len, n - c)
        env = _env(m, sr, 0.01, 0.05)
        bass = _harmonic_tone(np.full(m, root), sr, n_harm=6, tilt=1.4) * env
        _add(stems["bass"], c, _pan(0.30 * bass, 0.0))
        pad_env = _env(m, sr, 0.08, 0.15)
        for j, f in enumerate(triad):
            tone = _harmonic_tone(np.full(m, f), sr, n_harm=5, tilt=1.8) * pad_env
            _add(stems["other"], c, _pan(0.06 * tone, -0.75 if j % 2 == 0 else 0.7))

    # Vocal-like melody: random notes from the scale with vibrato, never repeating.
    t = 0
    while t < n:
        dur = int(rng.choice([0.5, 0.5, 1.0, 0.75]) * sr)
        dur = min(dur, n - t)
        if rng.random() < 0.15:  # a short rest
            t += dur
            continue
        note = rng.choice(_SCALE)
        tt = np.arange(dur) / sr
        freq = note * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * tt) * np.minimum(1, tt / 0.2))
        voice = _harmonic_tone(freq, sr, n_harm=10, tilt=1.1) * _env(dur, sr, 0.04, 0.08)
        _add(stems["vocals"], t, _pan(0.16 * voice, 0.0))
        t += dur

    mix = sum(stems.values())
    scale = 0.9 / max(float(np.abs(mix).max()), 1e-9)
    stems = {k: (v * scale).astype(np.float32) for k, v in stems.items()}
    mix = sum(stems.values()).astype(np.float32)
    return mix, stems
