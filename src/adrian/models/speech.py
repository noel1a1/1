"""Speech to text with Whisper small, on the CPU so the GPU stays free for the LLM."""

import io
import math

from faster_whisper import WhisperModel

from adrian.models.base import Transcript

MAX_BYTES = 15 * 1024 * 1024
MAX_SECONDS = 180


class WhisperSpeech:
    def __init__(self, size: str = "small"):
        self._model = WhisperModel(size, device="cpu", compute_type="int8")

    def transcribe(self, audio: bytes) -> Transcript:
        if not audio or len(audio) > MAX_BYTES:
            raise ValueError("recording is empty or larger than 15 MB")
        segments, info = self._model.transcribe(io.BytesIO(audio), vad_filter=True)
        if info.duration > MAX_SECONDS:
            raise ValueError("recording is longer than 3 minutes")
        parts = list(segments)
        if not parts:
            return Transcript("", info.language, -math.inf)
        total = sum(p.end - p.start for p in parts) or 1.0
        logprob = sum(p.avg_logprob * (p.end - p.start) for p in parts) / total
        return Transcript(" ".join(p.text.strip() for p in parts), info.language, logprob)
