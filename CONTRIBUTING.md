# Contributing to stemsplit

Thanks for helping! Bug reports, ideas and pull requests are all welcome.

stemsplit is shared under [CC BY-ND 4.0](LICENSE). You may send a change here as
a pull request, but please don't publish your own changed version.

## Set up

```bash
git clone https://github.com/arsha101/stemsplit.git
cd stemsplit
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,ui]"
```

## Before you open a pull request

```bash
ruff format .
ruff check .
pytest
```

All three must pass; CI runs them on Linux and Windows.

## Changing the separation

The tests in `tests/test_separator.py` measure quality (SDR) on the synthetic
demo song and fail if a stem gets worse than its minimum. If you improve the
algorithm:

1. Run `python examples/separate_demo.py` before and after, and put both tables
   in the pull request.
2. Check more than one demo seed (`make_demo_song(seed=...)`), so the change
   doesn't only suit one song.
3. If scores go up a lot, raise `MIN_SDR` in the test so the gain is kept.
4. Update the quality table in the README.

Please don't add audio files to the repository (copyright, and size). The demo
song is generated in code for that reason.

## Commit messages

Use short, imperative messages with a type prefix, for example
`feat: add pitch-based vocal mask`, `fix: handle 8-bit WAV`, `docs: ...`,
`test: ...`, `perf: ...`, `chore: ...`.

## Reporting a bug

Please include your operating system, Python version, `stemsplit --version`, the
exact command, and the full error message. If a specific file fails, describe
its format (for example "MP3, 48 kHz, mono"); you don't need to share the file.
