#!/usr/bin/env python3
"""speak_zh_repl.py — interactive Kaede-voice REPL.

Loads the F5-TTS-MLX model once, then prompts repeatedly for Chinese text.

Commands at the prompt:
    (just text)        synthesize and play
    :save              save the most recent clip to a named path
    :no-play           toggle autoplay off/on
    :ref <path> <txt>  swap reference clip + transcript at runtime
    :help              show this help
    :quit / Ctrl-D     exit

Run with the venv that has f5-tts-mlx installed, e.g.:
    ~/tts/mlx_explore/venv_mlx/bin/python ~/tts/tw_recording/speak_zh_repl.py
"""
from __future__ import annotations

import datetime as _dt
import shutil
import sys
from pathlib import Path

# Reuse engine + helpers from the sibling module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from speak_zh import (  # type: ignore
    DEFAULT_REF_TEXT,
    KaedeVoice,
    _autoplay,
    _pick_default_ref,
    _ts_path,
)


HELP = """\
Commands:
  (anything else)    speak the typed Chinese text
  :save <path.wav>   copy the last synthesized clip to <path.wav>
  :no-play           toggle autoplay
  :ref <wav> <text>  swap reference audio + ref-transcript
  :help              this help
  :quit              exit (Ctrl-D also works)
"""


def main() -> int:
    ref_audio = _pick_default_ref()
    if not ref_audio.exists():
        print(
            f"[repl] default ref clip missing at {ref_audio}.\n"
            "Run speak_zh.py with --ref/--ref-text once, or place the bundled "
            "clip at ref_audio/EP28_default_ref.wav.",
            file=sys.stderr,
        )
        return 1

    print("[repl] loading model (one-time, ~5–10s on first call)...")
    voice = KaedeVoice(ref_audio=ref_audio, ref_text=DEFAULT_REF_TEXT)
    print("[repl] ready. type Chinese text and hit enter. :help for commands.\n")

    autoplay = True
    last_clip: Path | None = None
    counter = 0

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line in (":quit", ":q", ":exit"):
            break
        if line in (":help", ":h", "?"):
            print(HELP)
            continue
        if line == ":no-play":
            autoplay = not autoplay
            print(f"[repl] autoplay = {autoplay}")
            continue
        if line.startswith(":save"):
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                print("[repl] usage: :save <path.wav>")
                continue
            if last_clip is None:
                print("[repl] no clip yet")
                continue
            dst = Path(parts[1]).expanduser()
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(last_clip, dst)
            print(f"[repl] copied -> {dst}")
            continue
        if line.startswith(":ref"):
            parts = line.split(maxsplit=2)
            if len(parts) < 3:
                print("[repl] usage: :ref <wav-path> <ref text>")
                continue
            new_ref = Path(parts[1]).expanduser()
            if not new_ref.exists():
                print(f"[repl] not found: {new_ref}")
                continue
            print("[repl] reloading model with new reference...")
            voice = KaedeVoice(ref_audio=new_ref, ref_text=parts[2])
            continue

        counter += 1
        out = _ts_path("kaede_zh_repl").with_name(
            f"kaede_zh_repl_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{counter:03d}.wav"
        )
        try:
            voice.synth_to_wav(line, out)
            last_clip = out
            print(f"   -> {out}")
            if autoplay:
                _autoplay(out)
        except Exception as exc:  # keep REPL alive
            print(f"[repl] synth failed: {exc}")

    print("[repl] bye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
