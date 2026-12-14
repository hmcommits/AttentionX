"""
AttentionX — AI Service (Low-RAM Cloud Pipeline)
================================================
Handles all interactions with:
  - Google Gemini Audio API → Speech-to-text transcription (zero local model RAM)
  - Google Gemini 2.5 Flash → Narrative arc extraction with viral scoring
"""

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_INLINE_AUDIO_LIMIT_BYTES = 10 * 1024 * 1024   # 10 MB inline threshold
_CHUNK_DURATION_SEC = 180                       # 3-min chunks prevent drift/truncation
_MAX_SINGLE_PASS_SEC = 210.0

_MIME_BY_SUFFIX = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
}


class _TranscriptSegmentSchema(BaseModel):
    """Strict schema enforced on Gemini structured audio transcription output."""
    start: float
    end: float
    text: str


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class TranscriptSegment:
    """A single timestamped segment from audio transcription."""
    start: float        # seconds
    end: float          # seconds
    text: str
    confidence: float = 1.0


@dataclass
class GoldenNugget:
    """
    A candidate viral clip identified by Gemini's narrative arc analysis.
    Spec-aligned dataclass: start, end, headline, rationale, viral_score.
    """
    start: float            # seconds
    end: float              # seconds
    headline: str           # punchy viral headline (<10 words)
    rationale: str          # 1-2 sentences why it will go viral
    viral_score: int        # 1-10 — hook strength score from Gemini
    duration: float         # computed: end - start
    transcript_snippet: str = ""

    def __post_init__(self):
        # Enforce 60s cap — safety net even if Gemini ignores the constraint
        if self.duration > 60.0:
            self.end = self.start + 60.0
            self.duration = 60.0
        # Clamp viral_score to 1-10
        self.viral_score = max(1, min(10, int(self.viral_score)))


# ---------------------------------------------------------------------------
# Shared Gemini Helpers (FFmpeg Probe + Transient Retry)
# ---------------------------------------------------------------------------

def _get_ffmpeg_exe() -> str:
    """Return system ffmpeg or imageio-ffmpeg bundled binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _probe_duration_seconds(media_path: Path) -> Optional[float]:
    """Read media duration via ffmpeg stderr without loading video frames into RAM."""
    try:
        proc = subprocess.run(
            [_get_ffmpeg_exe(), "-i", str(media_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
        if not match:
            return None
        h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
        duration = h * 3600 + m * 60 + s
        return duration if duration > 0 else None
    except Exception as exc:
        logger.debug(f"Could not probe duration for {media_path}: {exc}")
        return None


def _is_transient_gemini_error(exc: Exception) -> bool:
    """True for temporary capacity/rate-limit errors worth retrying or failing over."""
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("503", "429", "500", "502", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED")
    )


def _generate_with_retry(
    client: Any,
    model_candidates: list[str],
    contents: Any,
    config: Any,
):
    """
    Call client.models.generate_content with short backoff and model fallback
    on transient 503/429 spikes.
    """
    seen: list[str] = []
    for m in model_candidates:
        if m and m not in seen:
            seen.append(m)

    last_exc: Optional[Exception] = None
    for model_id in seen:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                if not _is_transient_gemini_error(exc):
                    raise
                wait_s = 1.5 * (attempt + 1)
                logger.warning(
                    f"Gemini transient error on {model_id} (attempt {attempt + 1}/2): "
                    f"{exc} — retrying in {wait_s:.1f}s"
                )
                time.sleep(wait_s)

    raise RuntimeError(f"Gemini API unavailable after retries: {last_exc}") from last_exc


# ---------------------------------------------------------------------------
# Transcription Service (Gemini Audio API)
# ---------------------------------------------------------------------------

_TRANSCRIPTION_PROMPT_TEMPLATE = (
    "Transcribe the speech in this audio verbatim into short, time-synced caption segments "
    "(roughly 2-5 seconds or 5-12 words per segment, suitable for vertical short-form captions).\n"
    "{duration_hint}"
    "Each item in the JSON array MUST contain start (seconds), end (seconds, > start), and text.\n"
    "If there is no intelligible speech, return []."
)


def _normalize_segments(
    raw_items: list[dict],
    duration_sec: Optional[float],
    offset_sec: float,
) -> list[TranscriptSegment]:
    """Validate, clamp, and normalize Gemini timestamp drift against known chunk duration."""
    cleaned: list[tuple[float, float, str]] = []
    max_end = 0.0

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        try:
            start = max(0.0, float(item["start"]))
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        max_end = max(max_end, end)
        cleaned.append((start, end, text))

    if not cleaned:
        return []

    # Correct linear timestamp drift when Gemini estimates beyond actual media duration
    scale = 1.0
    if duration_sec and duration_sec > 0 and max_end > duration_sec * 1.02:
        scale = duration_sec / max_end
        logger.debug(f"Normalizing Gemini timestamp drift by factor {scale:.4f}")

    segments: list[TranscriptSegment] = []
    for start, end, text in cleaned:
        s = start * scale
        e = end * scale
        if duration_sec and duration_sec > 0:
            s = min(s, duration_sec)
            e = min(e, duration_sec)
        if e - s < 0.05:
            continue
        segments.append(
            TranscriptSegment(
                start=round(offset_sec + s, 2),
                end=round(offset_sec + e, 2),
                text=text,
                confidence=1.0,
            )
        )

    return segments


class TranscriptionService:
    """
    Transcribes audio via the Gemini Audio API (zero local model RAM).
    Splits long audio into 3-minute MP3 chunks to prevent token truncation
    and timestamp drift while keeping memory usage negligible.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None,
        **_legacy_kwargs,
    ):
        self._explicit_api_key = api_key
        self._explicit_model_id = model_id

    def _resolve_config(self) -> tuple[str, list[str]]:
        api_key = self._explicit_api_key or os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Add it to your .env file or environment variables."
            )
        primary = (
            self._explicit_model_id
            or os.getenv("GEMINI_TRANSCRIPTION_MODEL_ID")
            or os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")
        )
        candidates = [primary, "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
        return api_key, candidates

    def _transcribe_single_file(
        self,
        client: Any,
        models: list[str],
        media_path: Path,
        duration_sec: Optional[float],
        offset_sec: float,
    ) -> list[TranscriptSegment]:
        from google.genai import types

        suffix = media_path.suffix.lower()
        mime_type = _MIME_BY_SUFFIX.get(suffix, "audio/mp3")
        file_size = media_path.stat().st_size

        duration_hint = (
            f"The total audio duration is {duration_sec:.2f} seconds. "
            f"Every start and end timestamp MUST fall within [0.0, {duration_sec:.2f}].\n"
            if duration_sec and duration_sec > 0
            else ""
        )
        prompt = _TRANSCRIPTION_PROMPT_TEMPLATE.format(duration_hint=duration_hint)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=list[_TranscriptSegmentSchema],
            temperature=0.1,
            max_output_tokens=8192,
        )

        uploaded_ref = None
        try:
            if file_size <= _INLINE_AUDIO_LIMIT_BYTES:
                part = types.Part.from_bytes(
                    data=media_path.read_bytes(),
                    mime_type=mime_type,
                )
                contents: Any = [part, prompt]
            else:
                logger.info(f"Uploading {media_path.name} ({file_size / 1_000_000:.1f} MB) via Gemini Files API...")
                uploaded_ref = client.files.upload(
                    file=str(media_path),
                    config=types.UploadFileConfig(mime_type=mime_type),
                )
                # Poll briefly if large video/audio is still processing
                deadline = time.time() + 120
                while getattr(getattr(uploaded_ref, "state", None), "name", None) == "PROCESSING":
                    if time.time() > deadline:
                        raise RuntimeError("Timed out waiting for Gemini File processing.")
                    time.sleep(2.0)
                    uploaded_ref = client.files.get(name=uploaded_ref.name)
                if getattr(getattr(uploaded_ref, "state", None), "name", None) == "FAILED":
                    raise RuntimeError("Gemini File processing failed.")
                contents = [uploaded_ref, prompt]

            response = _generate_with_retry(client, models, contents, config)
            raw_text = response.text or "[]"
        finally:
            if uploaded_ref is not None:
                try:
                    client.files.delete(name=uploaded_ref.name)
                except Exception as del_exc:
                    logger.debug(f"Non-critical remote file cleanup failure: {del_exc}")

        try:
            raw_items = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Gemini transcription returned invalid JSON: {exc}") from exc

        if not isinstance(raw_items, list):
            raise RuntimeError(f"Expected JSON array from transcription, got {type(raw_items).__name__}")

        return _normalize_segments(raw_items, duration_sec=duration_sec, offset_sec=offset_sec)

    def transcribe(self, audio_path: str) -> list[TranscriptSegment]:
        """
        Transcribe an audio (or fallback video) file via Gemini Audio API.

        This is a SYNCHRONOUS blocking call — invoke via asyncio.to_thread()
        from async FastAPI endpoints.
        """
        from google import genai

        media_path = Path(audio_path)
        if not media_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        api_key, models = self._resolve_config()
        client = genai.Client(api_key=api_key)
        total_duration = _probe_duration_seconds(media_path)

        logger.info(
            f"Transcribing via Gemini Audio API ({models[0]}): {media_path.name} "
            f"(duration={total_duration or '?'}s)"
        )

        # Single pass for short/medium clips or direct video fallbacks
        is_audio = media_path.suffix.lower() in {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
        if not is_audio or not total_duration or total_duration <= _MAX_SINGLE_PASS_SEC:
            segments = self._transcribe_single_file(
                client=client,
                models=models,
                media_path=media_path,
                duration_sec=total_duration,
                offset_sec=0.0,
            )
            logger.info(f"Gemini transcription complete: {len(segments)} segments ✓")
            return segments

        # Long audio: slice into 3-min mono MP3 chunks to prevent token limits & timestamp drift
        ffmpeg_exe = _get_ffmpeg_exe()
        all_segments: list[TranscriptSegment] = []
        with tempfile.TemporaryDirectory(prefix="attx_chunks_") as tmp_dir:
            pattern = str(Path(tmp_dir) / "chunk_%03d.mp3")
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i", str(media_path),
                    "-vn",
                    "-ac", "1",
                    "-ar", "16000",
                    "-b:a", "32k",
                    "-f", "segment",
                    "-segment_time", str(_CHUNK_DURATION_SEC),
                    pattern,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            chunk_files = sorted(Path(tmp_dir).glob("chunk_*.mp3"))
            if not chunk_files:
                raise RuntimeError("FFmpeg produced no audio chunks for transcription.")

            cumulative_offset = 0.0
            for idx, chunk_path in enumerate(chunk_files):
                chunk_dur = _probe_duration_seconds(chunk_path) or float(_CHUNK_DURATION_SEC)
                logger.info(
                    f"Transcribing chunk {idx + 1}/{len(chunk_files)} "
                    f"(offset={cumulative_offset:.1f}s, dur={chunk_dur:.1f}s)..."
                )
                chunk_segs = self._transcribe_single_file(
                    client=client,
                    models=models,
                    media_path=chunk_path,
                    duration_sec=chunk_dur,
                    offset_sec=cumulative_offset,
                )
                all_segments.extend(chunk_segs)
                cumulative_offset += chunk_dur

        logger.info(f"Gemini chunked transcription complete: {len(all_segments)} segments ✓")
        return all_segments



# ---------------------------------------------------------------------------
# Transcript Formatting
# ---------------------------------------------------------------------------

def _fmt_time(seconds: float) -> str:
    """Format seconds as H:MM:SS."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h}:{m:02d}:{s:02d}"


def _format_transcript_for_gemini(segments: list[TranscriptSegment]) -> str:
    """
    Convert segment list to a human-readable timestamped transcript.

    Format:
        [0:00:12 → 0:00:45] The biggest mistake founders make is hiring too early...
        [0:00:45 → 0:01:23] When you hire before product-market fit...

    This format lets Gemini reason about narrative arcs across time boundaries.
    """
    lines = [
        f"[{_fmt_time(seg.start)} → {_fmt_time(seg.end)}] {seg.text}"
        for seg in segments
        if seg.text.strip()
    ]
    return "\n".join(lines)


def _get_transcript_snippet(
    segments: list[TranscriptSegment],
    start: float,
    end: float,
) -> str:
    """Extract the raw transcript text covering [start, end] seconds."""
    relevant = [
        seg.text for seg in segments
        if seg.start >= start - 2 and seg.end <= end + 2
    ]
    snippet = " ".join(relevant).strip()
    return snippet[:400] + "…" if len(snippet) > 400 else snippet


# ---------------------------------------------------------------------------
# Gemini Narrative Analysis Service
# ---------------------------------------------------------------------------

_GEMINI_PROMPT_TEMPLATE = """\
You are AttentionX, an elite viral content strategist.

Analyse this video transcript and identify exactly {n_clips} clips that will perform \
best as viral short-form content (Reels / TikTok / Shorts).

Each clip MUST contain all three elements:
  1. VIRAL HOOK   — an opening line that stops the scroll instantly
  2. STORY ARC    — rising tension, conflict, or a curiosity gap that keeps viewers watching
  3. PAYOFF       — a satisfying resolution, insight, or surprising twist

Hard constraints:
  - Each clip must be AT MOST 60 seconds long  (end - start <= 60.0)
  - Clips must NOT overlap with each other
  - start and end values are in SECONDS from the beginning of the video
  - Prioritise emotional resonance and genuine insight over mere volume or excitement
  - viral_score must reflect the HOOK strength specifically (1 = weak, 10 = irresistible)

VIDEO TRANSCRIPT:
{transcript}

Return ONLY a valid JSON array with exactly {n_clips} objects — no extra text, no markdown:
[
  {{
    "start": <float, seconds>,
    "end": <float, seconds>,
    "headline": "<punchy viral headline, under 10 words>",
    "rationale": "<1-2 sentences — exactly WHY this specific clip will go viral>",
    "viral_score": <integer 1-10>
  }}
]
"""


class NarrativeAnalysisService:
    """
    Uses Gemini 2.5 Flash to identify narrative story arcs in a transcript.
    response_mime_type="application/json" forces clean parseable output.
    """

    def __init__(self, api_key: str, model_id: str = "gemini-2.5-flash"):
        self.api_key = api_key
        self.model_id = model_id

    def extract_golden_nuggets(
        self,
        segments: list[TranscriptSegment],
        max_clips: int = 3,
    ) -> list[GoldenNugget]:
        """
        Send the formatted transcript to Gemini and return GoldenNugget list.

        This is a SYNCHRONOUS blocking call — invoke via asyncio.to_thread().

        Args:
            segments:  Whisper transcription output.
            max_clips: Number of clips to identify (default 3).

        Returns:
            List of GoldenNugget sorted by viral_score descending.

        Raises:
            ValueError: If API key is missing or Gemini returns malformed JSON.
            RuntimeError: On Gemini API errors.
        """
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Add it to your .env file and restart the API."
            )

        if not segments:
            raise ValueError("Transcript is empty — cannot analyse a silent video.")

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)

        formatted = _format_transcript_for_gemini(segments)
        prompt = _GEMINI_PROMPT_TEMPLATE.format(
            n_clips=max_clips,
            transcript=formatted,
        )

        logger.info(
            f"Sending {len(segments)} segments to Gemini {self.model_id} "
            f"(requesting {max_clips} clips)..."
        )

        try:
            config = types.GenerateContentConfig(
                response_mime_type="application/json",  # Forces raw JSON output
                temperature=0.4,    # Low = consistent, structured JSON
                max_output_tokens=8192,  # Increased from 2048 to prevent JSON truncation
            )
            response = _generate_with_retry(
                client,
                [self.model_id, "gemini-2.5-flash-lite", "gemini-3-flash-preview"],
                prompt,
                config,
            )
            raw_json = response.text
        except Exception as exc:
            raise RuntimeError(f"Gemini API error: {exc}") from exc

        # Parse and validate the JSON
        try:
            clips_raw: list[dict] = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            logger.error(f"Gemini returned invalid JSON:\n{raw_json[:500]}")
            raise ValueError(f"Gemini returned malformed JSON: {exc}") from exc

        if not isinstance(clips_raw, list):
            raise ValueError(f"Expected JSON array, got {type(clips_raw).__name__}")

        nuggets: list[GoldenNugget] = []
        for item in clips_raw:
            try:
                start = float(item["start"])
                end = float(item["end"])
                duration = end - start

                nugget = GoldenNugget(
                    start=round(start, 2),
                    end=round(end, 2),
                    headline=str(item.get("headline", "Untitled Clip")),
                    rationale=str(item.get("rationale", "")),
                    viral_score=int(item.get("viral_score", 5)),
                    duration=round(duration, 2),
                    transcript_snippet=_get_transcript_snippet(segments, start, end),
                )
                nuggets.append(nugget)
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning(f"Skipping malformed clip entry {item}: {exc}")
                continue

        # Sort by viral_score descending
        nuggets.sort(key=lambda n: n.viral_score, reverse=True)

        logger.info(f"Gemini identified {len(nuggets)} golden nuggets ✓")
        return nuggets


# ---------------------------------------------------------------------------
# Orchestration: analyze_narrative_peaks()
# ---------------------------------------------------------------------------

def analyze_narrative_peaks(
    segments: list[TranscriptSegment],
    max_clips: int = 3,
) -> list[GoldenNugget]:
    """
    Convenience orchestrator: takes Whisper segments, returns GoldenNuggets.

    Reads GEMINI_API_KEY and GEMINI_MODEL_ID from environment.
    Designed to be called via asyncio.to_thread() from async endpoints.

    Args:
        segments:  Whisper output from TranscriptionService.transcribe().
        max_clips: How many golden nuggets to find.

    Returns:
        List of GoldenNugget sorted by viral_score descending.
    """
    api_key = os.getenv("GEMINI_API_KEY", "")
    model_id = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")

    service = NarrativeAnalysisService(api_key=api_key, model_id=model_id)
    return service.extract_golden_nuggets(segments, max_clips=max_clips)


# ---------------------------------------------------------------------------
# Convenience singleton factories
# ---------------------------------------------------------------------------

_transcription_service: Optional[TranscriptionService] = None


def get_transcription_service() -> TranscriptionService:
    global _transcription_service
    if _transcription_service is None:
        _transcription_service = TranscriptionService()
    return _transcription_service
