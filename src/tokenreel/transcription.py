"""Standalone local speech transcription and export."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .audio2video import stage_audio
from .timing import Word, to_srt


def transcribe_file(src: str | Path, language: str | None = "en") -> tuple[list[Word], float]:
    from .align import transcribe

    with TemporaryDirectory(prefix="tokenreel-transcribe-") as work:
        _, wav = stage_audio(src, Path(work))
        return transcribe(wav, language)


def format_transcript(words: list[Word], fmt: str = "txt") -> str:
    if fmt == "txt":
        return " ".join(w.text for w in words) + "\n"
    if fmt == "json":
        return json.dumps([asdict(w) for w in words], ensure_ascii=False, indent=2) + "\n"
    if fmt == "srt":
        return to_srt(words)
    if fmt == "vtt":
        # Convert timestamp separators only; preserve punctuation in speech.
        cues = []
        for line in to_srt(words).splitlines():
            if " --> " in line and line[:2].isdigit():
                line = line.replace(",", ".")
            cues.append(line)
        return "WEBVTT\n\n" + "\n".join(cues) + "\n"
    raise ValueError(f"unsupported transcript format: {fmt}")
