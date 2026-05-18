#!/usr/bin/env python3
"""speak_zh.py — synthesize Kaede's voice speaking Chinese text via F5-TTS-MLX.

Quick usage:
    python speak_zh.py "你好，今天天氣很好"
    python speak_zh.py "你好" -o /tmp/hello.wav
    python speak_zh.py --text-file lines.txt
    python speak_zh.py "你好" --no-play
    python speak_zh.py "你好" --ref /path/to/other_ref.wav --ref-text "對應的中文"

Requires the venv at ~/tts/mlx_explore/venv_mlx (where f5-tts-mlx is installed).
On first run F5-TTS-MLX auto-downloads its weights from HuggingFace (~1 GB).

Default reference clip: ~/tts/_f5_tts_test/ref_24k.wav (EP28_0246, 7.2 s @ 24kHz).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ----------------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------------

# The 7.2 s clip used in the F5-TTS-MLX test report (already 24 kHz mono).
DEFAULT_REF_AUDIO = Path(
    os.environ.get(
        "KAEDE_REF_AUDIO",
        str(Path.home() / "tts" / "_f5_tts_test" / "ref_24k.wav"),
    )
)
DEFAULT_REF_TEXT = (
    "大家可以想像就是爲什麼我們這麼少的本金是可以這麼快速的在翻來翻去"
)

# Co-located ref clip when this script is shipped as part of a repo.
SCRIPT_DIR = Path(__file__).resolve().parent
BUNDLED_REF = SCRIPT_DIR / "ref_audio" / "EP28_default_ref.wav"

SAMPLE_RATE = 24_000


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _pick_default_ref() -> Path:
    """Prefer the bundled ref clip; fall back to the original test clip."""
    if BUNDLED_REF.exists():
        return BUNDLED_REF
    return DEFAULT_REF_AUDIO


def _ensure_24k(path: Path) -> Path:
    """Return a 24 kHz mono wav path. Resample with ffmpeg if needed."""
    import soundfile as sf  # local import to keep --help fast

    info = sf.info(str(path))
    if info.samplerate == SAMPLE_RATE and info.channels == 1:
        return path

    if shutil.which("ffmpeg") is None:
        raise SystemExit(
            f"Reference audio is {info.samplerate} Hz / {info.channels}ch but ffmpeg "
            f"is not on PATH; cannot resample to 24 kHz mono."
        )

    tmp = Path(tempfile.gettempdir()) / f"_kaede_ref_24k_{os.getpid()}.wav"
    print(f"[speak_zh] resampling ref {info.samplerate}->{SAMPLE_RATE} -> {tmp}")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(path),
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            str(tmp),
        ],
        check=True,
    )
    return tmp


def _autoplay(path: Path) -> None:
    if shutil.which("afplay"):
        subprocess.run(["afplay", str(path)], check=False)
    elif shutil.which("aplay"):
        subprocess.run(["aplay", "-q", str(path)], check=False)
    else:
        print(f"[speak_zh] no audio player found; output saved at {path}")


# ----------------------------------------------------------------------------
# Engine — load model once, generate many times
# ----------------------------------------------------------------------------


class KaedeVoice:
    """Wrap F5-TTS-MLX so the model loads once and we can generate repeatedly."""

    def __init__(self, ref_audio: Path, ref_text: str, model_name: str = "lucasnewman/f5-tts-mlx"):
        import mlx.core as mx
        import soundfile as sf

        from f5_tts_mlx.cfm import F5TTS
        from f5_tts_mlx.generate import (
            FRAMES_PER_SEC,
            SAMPLE_RATE as F5_SR,
            TARGET_RMS,
            estimated_duration,
        )
        from f5_tts_mlx.utils import convert_char_to_pinyin

        if F5_SR != SAMPLE_RATE:
            raise RuntimeError(f"f5_tts_mlx SAMPLE_RATE changed: {F5_SR}")

        self._mx = mx
        self._F5TTS = F5TTS
        self._convert_char_to_pinyin = convert_char_to_pinyin
        self._estimated_duration = estimated_duration
        self._FRAMES_PER_SEC = FRAMES_PER_SEC
        self._TARGET_RMS = TARGET_RMS
        self._sf = sf

        ref_audio = _ensure_24k(ref_audio)
        audio_np, sr = sf.read(str(ref_audio))
        if sr != SAMPLE_RATE:
            raise RuntimeError(f"ref still not 24kHz after resample: {sr}")
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)

        audio = mx.array(audio_np)
        rms = mx.sqrt(mx.mean(mx.square(audio)))
        if float(rms) < TARGET_RMS:
            audio = audio * TARGET_RMS / rms

        self._audio = audio
        self._ref_text = ref_text
        self._ref_audio_path = ref_audio

        print(f"[speak_zh] loading model {model_name} ...")
        self._model = F5TTS.from_pretrained(model_name)
        print(
            f"[speak_zh] ready. ref={ref_audio.name} "
            f"dur={audio.shape[0] / SAMPLE_RATE:.2f}s"
        )

    def synth(
        self,
        text: str,
        *,
        duration: float | None = None,
        steps: int = 8,
        speed: float = 1.0,
        seed: int | None = None,
    ):
        """Synthesize one chunk. Returns a numpy float32 array @ 24 kHz."""
        import numpy as np

        if duration is None:
            duration = self._estimated_duration(self._audio, self._ref_text, text, speed)

        duration_frames = int(duration * self._FRAMES_PER_SEC)
        gen_text = self._convert_char_to_pinyin([self._ref_text + " " + text])

        t0 = _dt.datetime.now()
        wave, _ = self._model.sample(
            self._mx.expand_dims(self._audio, axis=0),
            text=gen_text,
            duration=duration_frames,
            steps=steps,
            method="rk4",
            speed=speed,
            cfg_strength=2.0,
            sway_sampling_coef=-1.0,
            seed=seed,
        )
        wave = wave[self._audio.shape[0]:]
        self._mx.eval(wave)
        dt = (_dt.datetime.now() - t0).total_seconds()
        out = np.asarray(wave, dtype=np.float32)
        print(
            f"[speak_zh] gen {out.shape[0] / SAMPLE_RATE:.2f}s in {dt:.2f}s "
            f"(RTF {dt / max(out.shape[0] / SAMPLE_RATE, 1e-6):.2f})"
        )
        return out

    def synth_to_wav(self, text: str, out_path: Path, **kw) -> Path:
        wave = self.synth(text, **kw)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._sf.write(str(out_path), wave, SAMPLE_RATE)
        return out_path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _ts_path(prefix: str = "kaede_zh", ext: str = "wav") -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(f"/tmp/{prefix}_{stamp}.{ext}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Speak Chinese text in Kaede's cloned voice (F5-TTS-MLX).",
    )
    p.add_argument("text", nargs="?", help="Chinese text to synthesize")
    p.add_argument("-o", "--output", type=Path, help="Output wav path")
    p.add_argument("--ref", type=Path, default=None, help="Reference audio override")
    p.add_argument(
        "--ref-text",
        default=None,
        help="Reference transcript (required if --ref differs from default)",
    )
    p.add_argument("--no-play", action="store_true", help="Don't autoplay via afplay")
    p.add_argument(
        "--text-file",
        type=Path,
        help="Read one sentence per line from FILE and synthesize each (1 s gap).",
    )
    p.add_argument("--duration", type=float, help="Override duration (seconds)")
    p.add_argument("--steps", type=int, default=8, help="Flow-matching steps (default 8)")
    p.add_argument("--speed", type=float, default=1.0, help="Speed (default 1.0)")
    p.add_argument("--seed", type=int, help="RNG seed for reproducibility")
    args = p.parse_args(argv)

    if not args.text and not args.text_file:
        p.error("provide either positional TEXT or --text-file FILE")

    # Resolve ref
    if args.ref is not None:
        if not args.ref.exists():
            p.error(f"--ref does not exist: {args.ref}")
        ref_audio = args.ref
        if args.ref_text is None:
            print(
                "[speak_zh] WARN: custom --ref provided without --ref-text; "
                "using the default ref text (may produce odd timing/timbre).",
                file=sys.stderr,
            )
            ref_text = DEFAULT_REF_TEXT
        else:
            ref_text = args.ref_text
    else:
        ref_audio = _pick_default_ref()
        if not ref_audio.exists():
            p.error(
                f"default reference clip not found at {ref_audio}. "
                "Pass --ref + --ref-text or place the bundled clip at "
                f"{BUNDLED_REF}."
            )
        ref_text = args.ref_text or DEFAULT_REF_TEXT

    voice = KaedeVoice(ref_audio=ref_audio, ref_text=ref_text)

    # ---- batch mode ----
    if args.text_file:
        import time
        lines = [
            ln.strip()
            for ln in args.text_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not lines:
            p.error(f"--text-file is empty: {args.text_file}")
        out_dir = args.output if args.output else Path(_ts_path().with_suffix(""))
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, line in enumerate(lines, 1):
            outp = out_dir / f"line_{i:03d}.wav"
            print(f"\n[{i}/{len(lines)}] {line}")
            voice.synth_to_wav(
                line, outp,
                duration=args.duration, steps=args.steps,
                speed=args.speed, seed=args.seed,
            )
            if not args.no_play:
                _autoplay(outp)
            if i < len(lines):
                time.sleep(1.0)  # 1 s gap between sentences
        print(f"\n[speak_zh] wrote {len(lines)} clips to {out_dir}")
        return 0

    # ---- single mode ----
    out = args.output if args.output else _ts_path()
    voice.synth_to_wav(
        args.text, out,
        duration=args.duration, steps=args.steps,
        speed=args.speed, seed=args.seed,
    )
    print(f"[speak_zh] -> {out}")
    if not args.no_play:
        _autoplay(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
