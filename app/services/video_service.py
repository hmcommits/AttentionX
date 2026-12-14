"""
AttentionX — Video Service (Low-RAM Cloud Pipeline)
====================================================
Handles all video processing:
  - extract_audio()       → 16kHz mono MP3 via ffmpeg (zero MoviePy RAM load)
  - get_video_metadata()  → duration/resolution/fps via MoviePy
  - render_clip()         → 9:16 crop + tight caption pills + capped-res encode
  - get_face_center()     → OpenCV Haar Cascade face detection (graceful fallback)
  - get_font_path()       → Cross-platform Windows/Linux font discovery
"""

import gc
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OpenCV Haar Cascade Face Detector (lazy singleton, ~5 MB RAM)
# ---------------------------------------------------------------------------

_FACE_CASCADE = None
_FACE_CASCADE_CHECKED = False


def _get_face_cascade():
    """Lazy-load OpenCV Haar frontal face cascade once per process."""
    global _FACE_CASCADE, _FACE_CASCADE_CHECKED
    if not _FACE_CASCADE_CHECKED:
        _FACE_CASCADE_CHECKED = True
        try:
            import cv2

            if not hasattr(cv2, "CascadeClassifier"):
                logger.warning(
                    "cv2.CascadeClassifier unavailable in installed OpenCV build — using centre crop."
                )
                return None

            xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if not os.path.exists(xml_path):
                logger.warning(f"Haar cascade XML missing ({xml_path}) — using centre crop.")
                return None

            cascade = cv2.CascadeClassifier(xml_path)
            if cascade.empty():
                logger.warning("Failed to load Haar cascade classifier — using centre crop.")
                return None

            _FACE_CASCADE = cascade
            logger.info("OpenCV Haar Cascade face detector loaded ✓")
        except Exception as exc:
            logger.warning(
                f"OpenCV face detector unavailable — face-tracking disabled, using centre crop. "
                f"Reason: {exc}"
            )
    return _FACE_CASCADE


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class VideoMetadata:
    """
    Metadata extracted from a source video file by MoviePy.
    If extraction fails, metadata_available=False and all numeric fields are 0.
    """
    duration_seconds: float
    duration_formatted: str    # "H:MM:SS"
    width: int
    height: int
    fps: float
    metadata_available: bool = True


@dataclass
class AudioSpike:
    """A detected audio energy spike — secondary virality signal."""
    timestamp: float    # seconds
    energy: float       # RMS energy normalised 0.0–1.0
    duration: float     # seconds around the spike


@dataclass
class RenderedClip:
    """Result of the video rendering pipeline."""
    job_id: str
    clip_index: int
    output_path: str
    duration: float     # seconds
    width: int
    height: int
    face_tracked: bool  # whether MediaPipe successfully tracked a face


# ---------------------------------------------------------------------------
# Helper: Format seconds → H:MM:SS
# ---------------------------------------------------------------------------

def _format_duration(seconds: float) -> str:
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Font Discovery (2026 Windows refinement)
# ---------------------------------------------------------------------------

def get_font_path(size: int = 36):
    """
    Discover the best available system font for caption rendering.

    Checks Windows system fonts first, then common Linux (Debian/Ubuntu) fonts,
    with PIL bitmap font as universal fallback.
    """
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for path in candidates:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                logger.debug(f"Font loaded: {path} @ {size}pt")
                return font
            except Exception:
                continue

    # Absolute fallback — always works on every platform
    logger.debug("Using PIL default bitmap font (no system font found)")
    try:
        return ImageFont.load_default(size=size)   # Pillow ≥ 10.1
    except TypeError:
        return ImageFont.load_default()             # older Pillow


# ---------------------------------------------------------------------------
# Text Utility
# ---------------------------------------------------------------------------

def _wrap_text(draw, text: str, font, max_width: int) -> list[str]:
    """Word-wrap text to fit within max_width pixels."""
    words = text.split()
    lines: list[str] = []
    current: list[str] = []

    for word in words:
        test = " ".join(current + [word])
        try:
            bbox = draw.textbbox((0, 0), test, font=font)
            w = bbox[2] - bbox[0]
        except AttributeError:
            w, _ = draw.textsize(test, font=font)

        if w <= max_width:
            current.append(word)
        else:
            if current:
                lines.append(" ".join(current))
            current = [word]

    if current:
        lines.append(" ".join(current))

    return lines if lines else [text[:60]]


# ---------------------------------------------------------------------------
# Caption Overlay Factories (PIL → numpy RGBA, NO ImageMagick)
# ---------------------------------------------------------------------------

def _draw_headline_overlay(w: int, h: int, text: str) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Tight glassmorphic headline pill for the top of the frame.

    Allocates only (bar_w, bar_h) RGBA pixels instead of a full (w, h) canvas
    to minimize RAM usage during MoviePy compositing.
    Returns (rgba_array, (x_pos, y_pos)).
    """
    from PIL import Image, ImageDraw

    margin = 24
    font_size = max(18, min(32, h // 22))
    font = get_font_path(size=font_size)

    display = text[:45] + "…" if len(text) > 45 else text

    # Measure text using a tiny scratch draw context
    scratch = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    try:
        bbox = scratch.textbbox((0, 0), display, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        tw, th = scratch.textsize(display, font=font)

    pad_x, pad_y = 18, 10
    bar_w = max(40, min(tw + pad_x * 2, w - margin * 2))
    bar_h = max(24, th + pad_y * 2)

    img = Image.new("RGBA", (bar_w, bar_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        [0, 0, bar_w - 1, bar_h - 1],
        radius=14,
        fill=(0, 0, 0, 160),
    )

    tx = max(pad_x, (bar_w - tw) // 2)
    draw.text((tx, pad_y), display, fill=(255, 255, 255, 255), font=font)

    bar_x0 = max(0, (w - bar_w) // 2)
    return np.array(img), (bar_x0, margin)


def _draw_caption_overlay(w: int, h: int, text: str) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Tight karaoke-style caption pill for the bottom of the frame.

    Allocates only (pill_w, pill_h) RGBA pixels instead of a full (w, h) canvas
    to cut per-caption overlay RAM by ~15-20x.
    Returns (rgba_array, (x_pos, y_pos)).
    """
    from PIL import Image, ImageDraw

    font_size = max(18, min(28, w // 20))
    font = get_font_path(size=font_size)

    scratch = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    max_text_w = max(80, int(w * 0.82))
    lines = _wrap_text(scratch, text, font, max_text_w)
    line_h = font_size + 6
    total_text_h = len(lines) * line_h

    pad_x, pad_y = 16, 10
    pill_w = min(max(80, w - 16), max_text_w + pad_x * 2)
    pill_h = max(24, total_text_h + pad_y * 2)

    img = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        [0, 0, pill_w - 1, pill_h - 1],
        radius=10,
        fill=(0, 0, 0, 180),
    )

    y = pad_y
    for line in lines:
        try:
            bbox = draw.textbbox((0, 0), line, font=font)
            lw = bbox[2] - bbox[0]
        except AttributeError:
            lw, _ = draw.textsize(line, font=font)
        x = max(pad_x, (pill_w - lw) // 2)
        draw.text((x, y), line, fill=(255, 255, 255, 255), font=font)
        y += line_h

    margin_bottom = 40
    pill_x0 = max(0, (w - pill_w) // 2)
    pill_y0 = max(0, h - pill_h - margin_bottom)
    return np.array(img), (pill_x0, pill_y0)


# ---------------------------------------------------------------------------
# Face Detection & Smart Crop (OpenCV Haar Cascade)
# ---------------------------------------------------------------------------

def get_face_center(frame_rgb: np.ndarray, detector) -> Optional[int]:
    """
    Run OpenCV Haar face detection on a downscaled grayscale frame and return
    the horizontal center X pixel of the largest face in original coordinates.
    """
    import cv2

    h, w = frame_rgb.shape[:2]
    if w <= 0 or h <= 0:
        return None

    scale = min(1.0, 640.0 / float(w))
    if scale < 1.0:
        small = cv2.resize(
            frame_rgb,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = frame_rgb

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(24, 24),
    )
    if faces is None or len(faces) == 0:
        return None

    # Track the largest face in frame
    x, _y, fw, _fh = max(faces, key=lambda rect: int(rect[2]) * int(rect[3]))
    face_cx = int((x + fw / 2.0) / scale)
    return max(0, min(face_cx, w - 1))


def sample_face_position(clip, n_samples: int = 5) -> tuple[int, bool]:
    """
    Sample N evenly-spaced frames from a clip, detect faces via OpenCV Haar
    Cascade, and return median X centre. Falls back cleanly to centre crop.
    """
    detector = _get_face_cascade()
    if detector is None:
        return clip.w // 2, False

    centers: list[int] = []
    times = np.linspace(0, max(0, clip.duration - 0.1), n_samples)
    for t in times:
        try:
            frame_rgb = clip.get_frame(t)
            cx = get_face_center(frame_rgb, detector)
            if cx is not None:
                centers.append(cx)
        except Exception as frame_exc:
            logger.debug(f"Frame {t:.1f}s detection error: {frame_exc}")
            continue

    if centers:
        return int(np.median(centers)), True

    logger.info("No face detected in sampled frames — using centre crop")
    return clip.w // 2, False


def compute_crop_box(frame_w: int, frame_h: int, face_cx: int) -> tuple[int, int, int, int]:
    """
    Compute a 9:16 crop box centred on the detected face.

    Crop math:
        crop_width = frame_height × (9/16)
        x1 = clamp(face_cx - crop_width/2, 0, frame_w - crop_width)

    Returns:
        (x1, y1, x2, y2) — pixel coordinates for MoviePy clip.cropped()
    """
    crop_w = int(frame_h * 9 / 16)
    
    # Ensure crop width is divisible by 2 for H.264 yuv420p support
    if crop_w % 2 != 0:
        crop_w -= 1
        
    x1 = face_cx - crop_w // 2
    # Clamp to frame bounds
    x1 = max(0, min(x1, frame_w - crop_w))
    
    # Ensure crop height is divisible by 2
    y2 = frame_h
    if y2 % 2 != 0:
        y2 -= 1
        
    return (x1, 0, x1 + crop_w, y2)


# ---------------------------------------------------------------------------
# Audio Extraction
# ---------------------------------------------------------------------------

def _get_ffmpeg_exe() -> str:
    """Return system ffmpeg or imageio-ffmpeg bundled binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_audio(video_path: str, output_dir: Optional[str] = None) -> str:
    """
    Extract the audio track from a video file as a lightweight 16kHz mono MP3
    using ffmpeg directly (avoids loading VideoFileClip into Python RAM).

    Raises:
        FileNotFoundError: video_path does not exist.
        ValueError:        Video has no audio track.
        RuntimeError:      ffmpeg failure.
    """
    src_path = Path(video_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(output_dir) if output_dir else src_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "audio.mp3"

    logger.info(f"Extracting 16kHz mono MP3: {src_path} → {output_path}")

    cmd = [
        _get_ffmpeg_exe(),
        "-y",
        "-i", str(src_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "32k",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        if "does not contain any stream" in err or "Output file does not contain" in err:
            raise ValueError(f"Video '{src_path.name}' has no audio track.")
        raise RuntimeError(f"Audio extraction failed: {err[-400:]}")

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise ValueError(f"Video '{src_path.name}' produced empty audio.")

    logger.info(f"Audio extracted: {output_path.stat().st_size / 1_000:.0f} KB")
    return str(output_path)


# ---------------------------------------------------------------------------
# Metadata Extraction
# ---------------------------------------------------------------------------

def get_video_metadata(file_path: str) -> VideoMetadata:
    """
    Extract duration, resolution, and FPS from a video file using MoviePy.

    Safe: always returns a VideoMetadata (metadata_available=False on error).
    Must be called via asyncio.to_thread() from async FastAPI endpoints.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"get_video_metadata: file not found → {file_path}")
        return _unavailable_metadata()

    clip = None
    try:
        from moviepy import VideoFileClip

        logger.info(f"Opening VideoFileClip: {file_path}")
        clip = VideoFileClip(str(path), audio=False)
        duration_secs = float(clip.duration or 0.0)
        width, height = clip.size
        fps = float(clip.fps or 0.0)

        return VideoMetadata(
            duration_seconds=round(duration_secs, 2),
            duration_formatted=_format_duration(duration_secs),
            width=int(width),
            height=int(height),
            fps=round(fps, 2),
            metadata_available=True,
        )

    except Exception as exc:
        logger.warning(f"get_video_metadata failed for '{file_path}': {exc}")
        return _unavailable_metadata()

    finally:
        if clip is not None:
            try:
                clip.close()
            except Exception:
                pass


def _unavailable_metadata() -> VideoMetadata:
    return VideoMetadata(
        duration_seconds=0.0,
        duration_formatted="Unknown",
        width=0,
        height=0,
        fps=0.0,
        metadata_available=False,
    )


# ---------------------------------------------------------------------------
# Main Rendering Function
# ---------------------------------------------------------------------------

def _probe_video_stream(source_path: Path) -> tuple[int, int, float, float]:
    """Read (width, height, fps, duration_s) via OpenCV without loading frames."""
    import cv2

    cap = cv2.VideoCapture(str(source_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {source_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        duration = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Invalid video dimensions ({w}x{h}) for: {source_path}")
        return w, h, (fps if fps > 0 else 24.0), duration
    finally:
        cap.release()


def _sample_face_position_cv2(
    source_path: Path,
    src_w: int,
    start: float,
    end: float,
    n_samples: int = 5,
) -> tuple[int, bool]:
    """
    Seek directly to N timestamps via cv2.VideoCapture and return median face X.
    Avoids decoding full clips through MoviePy.
    """
    detector = _get_face_cascade()
    if detector is None:
        return src_w // 2, False

    import cv2

    centers: list[int] = []
    cap = cv2.VideoCapture(str(source_path))
    try:
        if not cap.isOpened():
            return src_w // 2, False
        times = np.linspace(start, max(start, end - 0.1), n_samples)
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            cx = get_face_center(frame_rgb, detector)
            if cx is not None:
                centers.append(cx)
    finally:
        cap.release()

    if centers:
        return int(np.median(centers)), True
    logger.info("No face detected in sampled frames — using centre crop")
    return src_w // 2, False


def render_clip(
    source_path: str,
    job_dir: str,
    start: float,
    end: float,
    headline: str,
    nugget_index: int,
    transcript_segments: Optional[list[dict]] = None,
    face_track: bool = True,
    output_filename: Optional[str] = None,
) -> RenderedClip:
    """
    Fast, low-RAM 9:16 rendering pipeline using OpenCV seek + native FFmpeg filtergraph.
    Avoids MoviePy Python frame-by-frame compositing (~15-20x faster on 0.1 vCPU).
    """
    from PIL import Image

    src_path = Path(source_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Source video not found: {source_path}")

    job_dir_path = Path(job_dir)
    job_dir_path.mkdir(parents=True, exist_ok=True)
    clip_name = output_filename or f"clip_{nugget_index:02d}.mp4"
    output_path = job_dir_path / clip_name

    # Enforce 60s cap and non-zero clip duration
    start = max(0.0, float(start))
    end = min(float(end), start + 60.0)
    clip_dur = max(0.5, end - start)

    logger.info(
        f"[render_clip] Starting: {src_path.name} "
        f"[{start:.1f}s → {end:.1f}s] → {output_path.name}"
    )

    try:
        # ── 1. Fast stream probe ─────────────────────────────────────────────
        src_w, src_h, src_fps, _ = _probe_video_stream(src_path)
        target_fps = min(src_fps, 24.0)
        logger.info(f"[render_clip] Source: {src_w}×{src_h} @ {src_fps:.0f}fps (out {target_fps:.0f}fps)")

        # ── 2. Fast 5-frame face sampling ────────────────────────────────────
        face_cx, face_tracked = src_w // 2, False
        if face_track:
            try:
                face_cx, face_tracked = _sample_face_position_cv2(
                    src_path, src_w, start, end, n_samples=5
                )
            except Exception as fd_exc:
                logger.warning(f"[render_clip] Face sampling error: {fd_exc} — centre crop")

        logger.info(
            f"[render_clip] Face X={face_cx} "
            f"({'tracked' if face_tracked else 'centre crop'})"
        )

        # ── 3. 9:16 crop + cloud-friendly 720p cap ───────────────────────────
        x1, y1, x2, y2 = compute_crop_box(src_w, src_h, face_cx)
        crop_w, crop_h = x2 - x1, y2 - y1

        max_render_h = int(os.getenv("MAX_RENDER_HEIGHT", "720"))
        target_w, target_h = crop_w, crop_h
        if crop_h > max_render_h and max_render_h >= 240:
            target_h = max_render_h if max_render_h % 2 == 0 else max_render_h - 1
            target_w = int(round(crop_w * (target_h / float(crop_h))))
            if target_w % 2 != 0:
                target_w -= 1
            target_w = max(2, target_w)

        logger.info(f"[render_clip] Render frame: {target_w}×{target_h} (crop {crop_w}×{crop_h} @ x1={x1})")

        # ── 4. Render tight PNG pills + composite in native C FFmpeg ─────────
        with tempfile.TemporaryDirectory(prefix="attx_render_") as tmp_dir:
            tmp_path = Path(tmp_dir)

            hl_arr, hl_pos = _draw_headline_overlay(target_w, target_h, headline)
            hl_png = tmp_path / "headline.png"
            Image.fromarray(hl_arr).save(hl_png)

            cap_entries: list[tuple[Path, tuple[int, int], float, float]] = []
            if transcript_segments:
                for seg in transcript_segments:
                    seg_start = float(seg.get("start", 0.0)) - start
                    seg_end = float(seg.get("end", 0.0)) - start
                    text = str(seg.get("text", "")).strip()

                    if not text or seg_end <= 0 or seg_start >= clip_dur:
                        continue
                    seg_start = max(0.0, seg_start)
                    seg_end = min(clip_dur, seg_end)
                    if seg_end - seg_start < 0.1:
                        continue

                    cap_arr, cap_pos = _draw_caption_overlay(target_w, target_h, text)
                    cap_png = tmp_path / f"cap_{len(cap_entries):03d}.png"
                    Image.fromarray(cap_arr).save(cap_png)
                    cap_entries.append((cap_png, cap_pos, seg_start, seg_end))

            logger.info(f"[render_clip] {len(cap_entries)} karaoke caption segments")

            cmd = [
                _get_ffmpeg_exe(),
                "-y",
                "-ss", f"{start:.3f}",
                "-t", f"{clip_dur:.3f}",
                "-i", str(src_path),
                "-i", str(hl_png),
            ]
            for cap_png, _, _, _ in cap_entries:
                cmd.extend(["-i", str(cap_png)])

            filter_parts = [
                f"[0:v]crop={crop_w}:{crop_h}:{x1}:{y1},scale={target_w}:{target_h},fps={target_fps:.2f}[base]",
                f"[base][1:v]overlay={hl_pos[0]}:{hl_pos[1]}[v0]",
            ]
            prev = "v0"
            for idx, (_, pos, cs, ce) in enumerate(cap_entries):
                nxt = f"v{idx + 1}"
                inp_idx = idx + 2
                filter_parts.append(
                    f"[{prev}][{inp_idx}:v]overlay={pos[0]}:{pos[1]}:enable='between(t,{cs:.2f},{ce:.2f})'[{nxt}]"
                )
                prev = nxt

            cmd.extend([
                "-filter_complex", ";".join(filter_parts),
                "-map", f"[{prev}]",
                "-map", "0:a?",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "26",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-movflags", "+faststart",
                "-threads", "1",
                str(output_path),
            ])

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                err = (proc.stderr or "").strip()
                raise RuntimeError(f"FFmpeg encode failed: {err[-500:]}")

        file_size_mb = output_path.stat().st_size / 1_000_000
        logger.info(
            f"[render_clip] ✓ {output_path.name} — "
            f"{target_w}×{target_h}, {clip_dur:.1f}s, {file_size_mb:.1f}MB"
        )

        return RenderedClip(
            job_id=job_dir_path.name,
            clip_index=nugget_index,
            output_path=str(output_path),
            duration=round(clip_dur, 2),
            width=target_w,
            height=target_h,
            face_tracked=face_tracked,
        )

    except FileNotFoundError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Render failed: {exc}") from exc
    finally:
        gc.collect()


# ---------------------------------------------------------------------------
# Audio Analysis Service (stub — Librosa integration is future work)
# ---------------------------------------------------------------------------

class AudioSpikeService:
    """Detects high-energy moments in audio via Librosa (secondary virality signal)."""

    def __init__(self, energy_threshold: float = 0.75):
        self.energy_threshold = energy_threshold

    def detect_spikes(self, audio_path: str) -> list[AudioSpike]:
        logger.info(f"Detecting audio spikes (stub): {audio_path}")
        return [
            AudioSpike(timestamp=12.5, energy=0.91, duration=3.0),
            AudioSpike(timestamp=47.0, energy=0.88, duration=2.5),
        ]


# ---------------------------------------------------------------------------
# Convenience singleton factories
# ---------------------------------------------------------------------------

_audio_service: Optional[AudioSpikeService] = None


def get_audio_service() -> AudioSpikeService:
    global _audio_service
    if _audio_service is None:
        _audio_service = AudioSpikeService()
    return _audio_service
