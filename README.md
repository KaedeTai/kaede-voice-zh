# kaede-voice-zh

A tiny CLI wrapper around [F5-TTS-MLX](https://github.com/lucasnewman/f5-tts-mlx)
that synthesizes Chinese text in Kaede's cloned voice — zero-shot, no fine-tune,
~2 seconds per sentence on an Apple Silicon Mac.

```bash
# one-shot
python speak_zh.py "你好，今天天氣很好"

# save somewhere specific
python speak_zh.py "你好" -o /tmp/hello.wav

# batch from a file (one line per sentence, 1 s gap)
python speak_zh.py --text-file lines.txt

# interactive REPL
python speak_zh_repl.py
```

## Requirements

- macOS on Apple Silicon (M-series). F5-TTS-MLX uses Apple's MLX framework.
- Python 3.10+ in a virtual environment.
- `ffmpeg` on `PATH` (only needed if you pass a non-24 kHz reference clip).

Install:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On first run F5-TTS-MLX auto-downloads ~1 GB of model weights from HuggingFace
(`lucasnewman/f5-tts-mlx` + `lucasnewman/vocos-mlx`) and caches them under
`~/.cache/huggingface/`.

## How it works

Zero-shot voice cloning. The bundled reference clip
`ref_audio/EP28_default_ref.wav` is 7.2 s of Kaede speaking Mandarin, already
resampled to 24 kHz mono (F5-TTS-MLX's required sample rate). At generation
time the model conditions on that clip plus its transcript to produce new
speech in the same voice.

Internally the script:

1. Loads `f5_tts_mlx.cfm.F5TTS` once (≈5–10 s the first call, instant
   afterwards thanks to MLX lazy-loading).
2. Reads the reference wav, normalizes RMS to `0.1`.
3. Computes a duration estimate with `estimated_duration(ref, ref_text,
   gen_text)` — this is critical, the default heuristic truncates outputs to
   ≈0.5 s.
4. Calls `F5TTS.sample(...)` with 8 flow-matching steps (rk4 method).
5. Strips the reference portion off the front of the output and writes a
   24 kHz mono wav.
6. Plays it with `afplay` unless you pass `--no-play`.

Real-time factor ≈ 0.6–0.7 on M-series; first sentence takes a few extra
seconds for model warmup.

## CLI options

```
python speak_zh.py [TEXT] [-o OUT] [--ref WAV] [--ref-text TXT]
                   [--no-play] [--text-file FILE] [--duration SEC]
                   [--steps N] [--speed X] [--seed N]
```

| flag | what it does |
|---|---|
| `TEXT` | Chinese text to synthesize (positional) |
| `-o, --output` | output wav path (default `/tmp/kaede_zh_YYYYMMDD_HHMMSS.wav`) |
| `--ref` | swap reference audio (any sample rate; will resample to 24 kHz via ffmpeg) |
| `--ref-text` | transcript of the reference clip (required when overriding `--ref`) |
| `--no-play` | skip `afplay` autoplay |
| `--text-file` | read one sentence per line and synthesize each (1 s gap) |
| `--duration` | force a target duration in seconds (otherwise auto-estimated) |
| `--steps` | flow-matching steps (default 8, lower = faster + lower quality) |
| `--speed` | playback speed factor (default 1.0) |
| `--seed` | RNG seed for reproducibility |

You can also point the script at a different default ref clip without
editing it:

```bash
export KAEDE_REF_AUDIO=/path/to/other_ref_24k.wav
python speak_zh.py "你好"
```

## REPL commands

Inside `speak_zh_repl.py`:

```
> 你好                       # synthesize + play
> :save /tmp/hello.wav       # save the most recent clip
> :no-play                   # toggle autoplay
> :ref some.wav 對應文字     # swap reference at runtime
> :help                      # help
> :quit                      # exit (Ctrl-D also works)
```

## Quality notes

From the test report (4 sentences, faster-whisper transcription, CER after
trad→simp normalization):

| target | output | CER |
|---|---|---|
| 你好，這是我用 F5-TTS 訓練的中文聲音。 | 你好 这是我用i5 TTS训练的中文声音 | 0.105 |
| 今天天氣很好，我們去吃飯吧。 | 今天天气很好,我们去吃饭吧 | 0.000 |
| 麻煩你拿一份報告給我，謝謝。 | 麻烦你拿一份报告给我谢谢 | 0.000 |
| 我覺得人工智慧非常有趣。 | 我觉得人工智会非常有趣 | 0.091 |

Average CER **0.049** — about 6× better than the MeloTTS denoised baseline on
the same prompts.

## License / use

Reference clip is Kaede's own voice; please don't redistribute synthesized
clips as if they were someone else's. F5-TTS-MLX itself is MIT-licensed; see
upstream.
