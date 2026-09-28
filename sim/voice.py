"""Speech -> prompt for the pick policy, using Whisper locally (faster-whisper).

    pip install faster-whisper sounddevice
    python -m sim.voice            # say "pick up the red cube"; prints what it heard

The fine-tuned policy only ever saw a few phrasings ("pick up the red cube",
"grab the red cube", ...). to_prompt() maps whatever you said onto the canonical
"pick up the <colour> cube" so the policy stays in its training distribution.
Pass raw=True to send the transcript unchanged and test how well π₀.₅'s language
understanding generalises.
"""

from __future__ import annotations

import numpy as np

from sim import tabletop as T

SAMPLE_RATE = 16_000  # Whisper's native rate
_model = None


def _whisper(size: str = "base.en"):
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        # int8 on CPU keeps base.en fast on an M1 (well under a second for a 3 s clip).
        _model = WhisperModel(size, device="cpu", compute_type="int8")
    return _model


def record(seconds: float = 3.0) -> np.ndarray:
    import sounddevice as sd

    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def transcribe(audio: np.ndarray) -> str:
    segments, _ = _whisper().transcribe(audio, language="en", beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def to_prompt(text: str, raw: bool = False) -> str | None:
    """Canonical prompt for the colour mentioned, or None if no known colour was heard."""
    if raw:
        return text or None
    words = text.lower()
    for color in T.COLORS:
        if color in words:
            return f"pick up the {color} cube"
    return None


if __name__ == "__main__":
    input("Press Enter, then speak for 3 s...")
    heard = transcribe(record())
    print(f"heard: {heard!r} -> prompt: {to_prompt(heard)!r}")
