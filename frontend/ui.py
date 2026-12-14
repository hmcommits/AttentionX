"""
AttentionX — Streamlit Studio Frontend (Material 3 + Material Symbols)
======================================================================
Stage 1: Upload & Extract Info  → POST /api/v1/upload
Stage 2: Analyze for Virality   → POST /api/v1/analyze/{video_id}
Stage 3: Export 9:16 Shorts     → POST /api/v1/export/{video_id}/{nugget_index}
"""

import html
import os
import time
from pathlib import Path

import requests
import streamlit as st
from requests.exceptions import ConnectionError as RequestsConnectionError

# ---------------------------------------------------------------------------
# Page Config (must be the FIRST Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AttentionX — AI Shorts Studio",
    page_icon=":material/bolt:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Load Custom CSS
# ---------------------------------------------------------------------------
def _load_css():
    css_path = Path(__file__).parent / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_load_css()

# ---------------------------------------------------------------------------
# Constants & Config
# ---------------------------------------------------------------------------
API_BASE = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
ACCEPTED_TYPES = ["mp4", "mov"]


# ---------------------------------------------------------------------------
# Session State Initialisation
# ---------------------------------------------------------------------------
_defaults = {
    "video_id": None,
    "video_metadata": None,
    "source_file_path": None,
    "uploaded_filename": None,
    "uploaded_size_mb": None,
    "upload_error": None,
    # Analysis
    "golden_nuggets": [],
    "transcript_segment_count": 0,
    "analysis_done": False,
    "analysis_cached": False,
    "analysis_error": None,
}
for key, val in _defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ms(icon_name: str, filled: bool = False, extra_cls: str = "") -> str:
    """Return an inline Material Symbols Rounded <span>."""
    cls = "ms-icon"
    if filled:
        cls += " ms-icon-filled"
    if extra_cls:
        cls += f" {extra_cls}"
    return f'<span class="{cls}">{icon_name}</span>'


def _viral_badge_html(score: int) -> str:
    """Return coloured Material tonal badge HTML for viral score."""
    if score >= 8:
        css_class, icon, label = "vs-fire", "local_fire_department", f"{score}/10 Viral"
    elif score >= 5:
        css_class, icon, label = "vs-hot", "bolt", f"{score}/10 Strong"
    else:
        css_class, icon, label = "vs-warm", "bookmark", f"{score}/10 Solid"
    return f'<span class="vs-badge {css_class}">{_ms(icon, filled=True)} {label}</span>'


def _fmt_seconds(s: float) -> str:
    """Format seconds as M:SS."""
    m, sec = divmod(int(s), 60)
    return f"{m}:{sec:02d}"


def _render_stepper(video_ready: bool, analysis_done: bool) -> str:
    """Build single-block HTML for the live Material 1-2-3 studio stepper."""
    steps = [
        (
            "Upload Video",
            "Drop .mp4 or .mov source",
            "step-done" if video_ready else "step-active",
            "check_circle" if video_ready else "upload_file",
            video_ready,
        ),
        (
            "AI Analysis",
            "Gemini audio & story arcs",
            "step-done" if analysis_done else ("step-active" if video_ready else "step-pending"),
            "check_circle" if analysis_done else "auto_awesome",
            analysis_done,
        ),
        (
            "Export Shorts",
            "9:16 crop & karaoke captions",
            "step-active" if analysis_done else "step-pending",
            "smartphone",
            False,
        ),
    ]
    items_html = []
    for title, caption, state_cls, icon_name, is_filled in steps:
        items_html.append(
            f'<div class="step-item {state_cls}">'
            f'<div class="step-icon-box">{_ms(icon_name, filled=is_filled)}</div>'
            f'<div><div class="step-label">{title}</div>'
            f'<div class="step-caption">{caption}</div></div>'
            f"</div>"
        )
    return f'<div class="stepper-row">{"".join(items_html)}</div>'


@st.cache_data(show_spinner=False, max_entries=10)
def _fetch_clip_bytes(url: str) -> bytes:
    """Cache rendered MP4 bytes per clip URL so reruns never re-download."""
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    return resp.content


def _ensure_backend_awake(status_box=None, max_wait_s: int = 75) -> bool:
    """
    Ping /health before sending heavy requests. Handles Render free-tier
    cold boots (~30-60s) gracefully instead of failing immediately.
    """
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        if resp.status_code == 200:
            return True
    except requests.RequestException:
        pass

    if status_box is not None:
        status_box.write(
            ":material/hourglass_top: Waking up backend server (free-tier cold start takes ~30–60s)..."
        )

    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        time.sleep(3.0)
        try:
            resp = requests.get(f"{API_BASE}/health", timeout=5)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            continue
    return False


def _reset_session():
    for k in list(st.session_state.keys()):
        if k.startswith(("clip_data_", "clip_error_")):
            del st.session_state[k]
    for k, v in _defaults.items():
        st.session_state[k] = v


# ---------------------------------------------------------------------------
# Sidebar — Studio Settings & Active Job
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## :material/bolt: AttentionX")
    st.caption("AI Narrative Shorts Studio")
    st.markdown("---")

    st.markdown("### :material/tune: Clip Settings")
    max_clips = st.slider(
        "Golden Nuggets to find",
        min_value=1,
        max_value=10,
        value=3,
        help="How many top narrative moments Gemini extracts",
    )
    face_track = st.toggle(
        "Smart face-tracking crop",
        value=True,
        help="Tracks the dominant speaker horizontally for 9:16 vertical framing",
    )

    st.markdown("---")
    st.markdown("### :material/auto_awesome: Pipeline")
    st.markdown(
        "Uses **Gemini 2.5 Flash** for audio transcription and **Narrative Intelligence** "
        "(Hook → Story Arc → Payoff), paired with **OpenCV** face framing and **FFmpeg** rendering."
    )

    if st.session_state.video_id:
        st.markdown("---")
        st.markdown("### :material/theaters: Active Job")
        if st.session_state.uploaded_filename:
            st.caption(st.session_state.uploaded_filename)
        st.code(st.session_state.video_id[:18] + "…", language=None)
        if st.button("New Project", icon=":material/delete_outline:", use_container_width=True):
            _reset_session()
            st.rerun()


# ---------------------------------------------------------------------------
# Main — Compact Studio Header & Live Stepper
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="studio-hero">
        <div class="hero-top">
            <span class="hero-badge-icon">{_ms("bolt", filled=True)}</span>
            <h1 class="hero-title">AttentionX</h1>
            <span class="hero-pill">{_ms("auto_awesome", filled=True)} AI Shorts Studio</span>
        </div>
        <p class="hero-sub">
            Turn long-form podcasts, interviews, and keynotes into vertical 9:16 Shorts using Narrative Intelligence.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    _render_stepper(
        video_ready=bool(st.session_state.video_id),
        analysis_done=bool(st.session_state.analysis_done),
    ),
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# ── STAGE 1: Upload Workspace ────────────────────────────────────────────────
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("### :material/upload_file: Step 1 — Upload Source Video")
    st.caption("Supports `.mp4` and `.mov` up to 500 MB. Longer videos yield stronger story arcs.")

    uploaded_file = st.file_uploader(
        label="Drop your video here or click to browse",
        type=ACCEPTED_TYPES,
        label_visibility="collapsed",
    )

    if uploaded_file and not st.session_state.video_id:
        c1, c2, c3 = st.columns(3)
        c1.caption(f":material/description: **File:** `{uploaded_file.name}`")
        c2.caption(f":material/video_file: **Size:** `{uploaded_file.size / 1_000_000:.1f} MB`")
        c3.caption(f":material/movie: **Format:** `{uploaded_file.type or 'video'}`")

    if st.session_state.upload_error:
        st.error(st.session_state.upload_error, icon=":material/error:")

    upload_btn = st.button(
        "Upload & Extract Info",
        icon=":material/cloud_upload:",
        disabled=uploaded_file is None,
        key="upload_btn",
        type="primary",
        use_container_width=True,
    )

if upload_btn and uploaded_file:
    _reset_session()

    with st.status("Uploading video to AttentionX...", expanded=True) as upload_status:
        if not _ensure_backend_awake(upload_status):
            msg = f"Cannot reach API server at {API_BASE}. Please verify it is running."
            st.session_state.upload_error = msg
            upload_status.update(label=msg, state="error", expanded=True)
            st.rerun()

        st.write(":material/verified: Verifying container signature (magic bytes)...")
        try:
            uploaded_file.seek(0)
            resp = requests.post(
                f"{API_BASE}/api/v1/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file,
                        uploaded_file.type or "video/mp4",
                    )
                },
                timeout=(10, None),
            )

            if resp.status_code == 201:
                data = resp.json()
                st.session_state.video_id = data["video_id"]
                st.session_state.source_file_path = data["file_path"]
                st.session_state.video_metadata = data["metadata"]
                st.session_state.uploaded_filename = data["original_filename"]
                st.session_state.uploaded_size_mb = data["file_size_mb"]
                meta = data["metadata"]

                st.write(":material/aspect_ratio: Extracted video metadata cleanly.")
                upload_status.update(
                    label=f"Uploaded {data['original_filename']} ({meta.get('duration_formatted', '?')})",
                    state="complete",
                    expanded=False,
                )
            else:
                err = resp.json().get("detail", resp.text)
                st.session_state.upload_error = err
                upload_status.update(
                    label=f"Upload rejected: {err}",
                    state="error",
                    expanded=True,
                )

        except RequestsConnectionError:
            msg = "Cannot connect to API server. Is `uvicorn app.main:app --reload` running?"
            st.session_state.upload_error = msg
            upload_status.update(label=msg, state="error", expanded=True)
        except Exception as exc:
            msg = str(exc)
            st.session_state.upload_error = msg
            upload_status.update(label=f"Unexpected error: {msg}", state="error", expanded=True)

    st.rerun()


# ---------------------------------------------------------------------------
# ── Uploaded Source Preview & Metadata ───────────────────────────────────────
# ---------------------------------------------------------------------------
if st.session_state.video_id and st.session_state.video_metadata:
    meta = st.session_state.video_metadata
    with st.container(border=True):
        st.markdown("#### :material/play_circle: Uploaded Source Overview")
        prev_col, info_col = st.columns([1.0, 1.15], gap="large")

        with prev_col:
            if uploaded_file is not None:
                st.video(uploaded_file)
            else:
                fname = html.escape(st.session_state.uploaded_filename or "source.mp4")
                fsize = st.session_state.uploaded_size_mb or 0.0
                st.info(
                    f"**{fname}** ({fsize:.1f} MB) is uploaded on the backend and ready.",
                    icon=":material/video_file:",
                )

        with info_col:
            short_id = html.escape(st.session_state.video_id[:8])
            dur_str = html.escape(str(meta.get("duration_formatted", "—")))
            res_str = f"{meta.get('width', 0)}×{meta.get('height', 0)}"
            fps_str = f"{meta.get('fps', 0):.0f} fps"
            st.markdown(
                f"""
                <div class="meta-grid">
                    <div class="meta-pill">
                        <div class="meta-label">{_ms("schedule")} Duration</div>
                        <div class="meta-val">{dur_str}</div>
                    </div>
                    <div class="meta-pill">
                        <div class="meta-label">{_ms("aspect_ratio")} Resolution</div>
                        <div class="meta-val">{res_str}</div>
                    </div>
                    <div class="meta-pill">
                        <div class="meta-label">{_ms("speed")} Frame Rate</div>
                        <div class="meta-val">{fps_str}</div>
                    </div>
                    <div class="meta-pill">
                        <div class="meta-label">{_ms("tag")} Job ID</div>
                        <div class="meta-val">{short_id}</div>
                    </div>
                </div>
                <div class="ready-banner">
                    {_ms("check_circle", filled=True)} Source ingested — ready for AI narrative analysis
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not meta.get("metadata_available", True):
                st.warning(
                    "Metadata extraction failed; processing will continue with fallback values.",
                    icon=":material/warning:",
                )


# ---------------------------------------------------------------------------
# ── STAGE 2: Analyze for Virality ────────────────────────────────────────────
# ---------------------------------------------------------------------------
if st.session_state.video_id and not st.session_state.analysis_done:
    with st.container(border=True):
        st.markdown("### :material/auto_awesome: Step 2 — Analyze for Virality")
        st.caption(
            f"Extracts lightweight 16kHz audio, transcribes via Gemini Audio API, and ranks the top "
            f"**{max_clips} Golden Nuggets** by Hook → Story Arc → Payoff strength."
        )

        if st.session_state.analysis_error:
            st.error(st.session_state.analysis_error, icon=":material/error:")

        analyze_btn = st.button(
            f"Analyze & Find Top {max_clips} Clips",
            icon=":material/insights:",
            key="analyze_btn",
            type="primary",
            use_container_width=True,
        )

    if analyze_btn:
        st.session_state.analysis_error = None

        with st.status("Running AI Narrative Analysis...", expanded=True) as analyze_status:
            if not _ensure_backend_awake(analyze_status):
                msg = f"Cannot reach API server at {API_BASE}. Please verify it is running."
                st.session_state.analysis_error = msg
                analyze_status.update(label=msg, state="error", expanded=True)
                st.rerun()

            st.write(":material/graphic_eq: Extracting compressed 16kHz mono audio (FFmpeg)...")
            time.sleep(0.25)
            st.write(":material/subtitles: Transcribing speech & timing segments via Gemini Audio API...")

            try:
                resp = requests.post(
                    f"{API_BASE}/api/v1/analyze/{st.session_state.video_id}",
                    params={"max_clips": max_clips},
                    timeout=(10, None),
                )

                if resp.status_code == 200:
                    data = resp.json()
                    nuggets = data.get("golden_nuggets", [])
                    segment_count = data.get("transcript_segment_count", 0)
                    is_cached = data.get("cached", False)

                    st.write(
                        f":material/auto_awesome: Identified **{len(nuggets)}** viral moments across "
                        f"**{segment_count}** transcript segments."
                    )

                    st.session_state.golden_nuggets = nuggets
                    st.session_state.transcript_segment_count = segment_count
                    st.session_state.analysis_done = True
                    st.session_state.analysis_cached = is_cached

                    cache_note = " (cached)" if is_cached else ""
                    analyze_status.update(
                        label=f"Found {len(nuggets)} Golden Nuggets!{cache_note}",
                        state="complete",
                        expanded=False,
                    )
                else:
                    try:
                        err = resp.json().get("detail", resp.text)
                    except Exception:
                        err = resp.text
                    st.session_state.analysis_error = err
                    analyze_status.update(
                        label=f"Error {resp.status_code}: {err}",
                        state="error",
                        expanded=True,
                    )

            except RequestsConnectionError:
                msg = "Cannot connect to API server."
                st.session_state.analysis_error = msg
                analyze_status.update(label=msg, state="error", expanded=True)
            except Exception as exc:
                msg = str(exc)
                st.session_state.analysis_error = msg
                analyze_status.update(label=f"Unexpected error: {msg}", state="error", expanded=True)

        st.rerun()


# ---------------------------------------------------------------------------
# ── STAGE 3: Golden Nuggets Studio & 9:16 Export ─────────────────────────────
# ---------------------------------------------------------------------------
if st.session_state.analysis_done and st.session_state.golden_nuggets:
    header_col, action_col = st.columns([4, 1.2], vertical_alignment="center")
    with header_col:
        cache_html = (
            f'<span class="cache-badge">{_ms("bolt", filled=True)} Cached</span>'
            if st.session_state.analysis_cached else ""
        )
        st.markdown(f"### :material/auto_fix_high: Golden Nuggets{cache_html}", unsafe_allow_html=True)
        n_segs = st.session_state.transcript_segment_count
        n_clips = len(st.session_state.golden_nuggets)
        st.caption(
            f"Gemini analyzed {n_segs} transcript segments and ranked {n_clips} viral-ready clips."
        )
    with action_col:
        if st.button("Re-Analyze", icon=":material/refresh:", key="reanalyze_btn", use_container_width=True):
            st.session_state.analysis_done = False
            st.session_state.golden_nuggets = []
            st.session_state.analysis_cached = False
            st.session_state.analysis_error = None
            for k in list(st.session_state.keys()):
                if k.startswith(("clip_data_", "clip_error_")):
                    del st.session_state[k]
            st.rerun()

    nuggets = sorted(
        st.session_state.golden_nuggets,
        key=lambda x: x.get("viral_score", 0),
        reverse=True,
    )

    for i, nugget in enumerate(nuggets):
        score = int(nugget.get("viral_score", 5))
        headline = html.escape(nugget.get("headline", f"Clip #{i + 1}"))
        rationale = html.escape(nugget.get("rationale", ""))
        start_s = float(nugget.get("start", 0.0))
        end_s = float(nugget.get("end", 0.0))
        duration = float(nugget.get("duration", end_s - start_s))
        snippet = html.escape(nugget.get("transcript_snippet", ""))
        badge_html = _viral_badge_html(score)

        with st.container(border=True):
            # Card Header
            st.markdown(
                f"""
                <div class="nugget-title-row">
                    <div class="nugget-headline">#{i + 1} · {headline}</div>
                    <div>{badge_html}</div>
                </div>
                <div class="nugget-meta">
                    <span class="nugget-meta-item">{_ms("schedule")} {_fmt_seconds(start_s)} → {_fmt_seconds(end_s)}</span>
                    <span class="nugget-meta-item">{_ms("timelapse")} {duration:.1f}s</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(max(0.0, min(1.0, score / 10)), text=f"Hook Strength: {score}/10")

            # Two-Column Studio Layout: Left = Story & Script, Right = 9:16 Export
            left_col, right_col = st.columns([1.3, 1.0], gap="large")

            with left_col:
                st.markdown("**:material/lightbulb: Why It's Viral**")
                if rationale:
                    st.markdown(f'<div class="nugget-rationale">{rationale}</div>', unsafe_allow_html=True)

                st.markdown("**:material/subtitles: Transcript Snippet**")
                if snippet:
                    st.markdown(f'<div class="nugget-transcript">{snippet}</div>', unsafe_allow_html=True)

            with right_col:
                clip_data_key = f"clip_data_{i}_{'ft' if face_track else 'cc'}"
                clip_error_key = f"clip_error_{i}"

                if st.session_state.get(clip_error_key):
                    st.error(f"Render failed: {st.session_state[clip_error_key]}", icon=":material/error:")
                    if st.button("Try Again", icon=":material/refresh:", key=f"retry_{i}", use_container_width=True):
                        st.session_state[clip_error_key] = None
                        st.rerun()

                elif st.session_state.get(clip_data_key):
                    clip_info = st.session_state[clip_data_key]
                    clip_url = clip_info["clip_url"]

                    # Centered vertical player column
                    _, vid_mid, _ = st.columns([0.12, 0.76, 0.12])
                    with vid_mid:
                        st.video(clip_url)

                    meta_parts = []
                    if clip_info.get("width") and clip_info.get("height"):
                        meta_parts.append(f"{clip_info['width']}×{clip_info['height']}")
                    meta_parts.append("Face-tracked" if clip_info.get("face_tracked") else "Centre crop")
                    if clip_info.get("cached"):
                        meta_parts.append("Cached")

                    st.markdown(
                        f'<div class="render-meta-pill">{_ms("check_circle", filled=True)} {" · ".join(meta_parts)}</div>',
                        unsafe_allow_html=True,
                    )

                    try:
                        clip_bytes = _fetch_clip_bytes(clip_url)
                        st.download_button(
                            label="Download Short",
                            icon=":material/download:",
                            data=clip_bytes,
                            file_name=f"attentionx_nugget_{i + 1}.mp4",
                            mime="video/mp4",
                            key=f"dl_btn_{i}_{'ft' if face_track else 'cc'}",
                            use_container_width=True,
                            type="primary",
                        )
                    except Exception:
                        st.markdown(f":material/download: [Download Rendered Clip]({clip_url})")

                else:
                    crop_mode_label = "OpenCV face-tracked crop" if face_track else "Centre 9:16 crop"
                    st.markdown(
                        f"""
                        <div class="preview-placeholder">
                            <div class="preview-placeholder-icon">{_ms("smartphone")}</div>
                            <div class="preview-placeholder-title">9:16 Vertical Short</div>
                            <div class="preview-placeholder-sub">
                                {crop_mode_label}<br>Glass headline + synced captions
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    render_btn = st.button(
                        "Generate Short",
                        icon=":material/movie:",
                        key=f"render_{i}",
                        use_container_width=True,
                        type="primary",
                    )

                    if render_btn:
                        st.session_state[clip_error_key] = None
                        with st.status("Rendering clip...", expanded=True) as render_status:
                            if not _ensure_backend_awake(render_status):
                                err = f"Cannot reach API server at {API_BASE}. Please verify it is running."
                                st.session_state[clip_error_key] = err
                                render_status.update(label=err, state="error", expanded=True)
                                st.rerun()

                            st.write(":material/crop: Computing 9:16 crop window (OpenCV face detection)...")
                            st.write(":material/subtitles: Drawing tight headline & karaoke caption overlays...")
                            st.write(":material/movie: Encoding MP4 (`libx264` + `yuv420p`)...")

                            try:
                                resp = requests.post(
                                    f"{API_BASE}/api/v1/export/{st.session_state.video_id}/{i}",
                                    params={"face_track": face_track},
                                    timeout=(10, None),
                                )
                                if resp.status_code == 200:
                                    data = resp.json()
                                    st.session_state[clip_data_key] = data
                                    render_status.update(
                                        label="Vertical clip ready!",
                                        state="complete",
                                        expanded=False,
                                    )
                                else:
                                    err = resp.json().get("detail", "Render failed")
                                    st.session_state[clip_error_key] = err
                                    render_status.update(label=err, state="error", expanded=True)
                            except RequestsConnectionError:
                                err = "Cannot connect to API server."
                                st.session_state[clip_error_key] = err
                                render_status.update(label=err, state="error", expanded=True)
                            except Exception as exc:
                                err = str(exc)
                                st.session_state[clip_error_key] = err
                                render_status.update(label=err, state="error", expanded=True)

                        st.rerun()
