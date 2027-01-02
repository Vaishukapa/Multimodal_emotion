from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import csv
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from sqlite3 import Error as DatabaseError
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from face_tracks import FaceTracks
from fusion import fuse
from local_login import (
    MAX_PASSWORD_LENGTH,
    MAX_USERNAME_LENGTH,
    MIN_PASSWORD_LENGTH,
    change_password,
    create_account,
    read_account,
    reset_password,
    rotate_recovery_code,
    verify_password,
)
from media import MediaBuffer, WINDOW_SECONDS

MODALITIES = {"face": "Facial expression", "voice": "Speech emotion", "text": "Text sentiment"}
DISPLAY_LABELS = {
    "hap": "Happy", "neu": "Neutral", "ang": "Angry",
    "fear": "Fearful", "disgust": "Disgusted", "surprise": "Surprised",
}
SUMMARY_LABELS = {
    "face": ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"),
    "voice": ("ang", "hap", "neu", "sad"),
    "text": ("positive", "negative"),
}
SUMMARY_COLORS = {
    "Happy": "#E6A521", "Sad": "#4893E8", "Angry": "#E65E6F",
    "Neutral": "#7889AA", "Fearful": "#9C77E1", "Disgusted": "#239D86",
    "Surprised": "#E98146", "Positive": "#299E76", "Negative": "#C86699",
}
FACE_CLASSES = "Angry, Disgusted, Fearful, Happy, Neutral, Sad, and Surprised"
FACE_CLOSE_SCORE_GAP = 0.10
APP_TITLE = "Multimodal Emotion and Behaviour Intelligence"
BRAND = "MoodLens"
PAGES = ("Home", "Sample Scenarios", "Live Analysis", "Photo Analysis", "Account")
SPEECH_LANGUAGES = {"en": "English"}
TOOLBAR = Path(__file__).with_name("dashboard_tools")
PERSON_COLORS = ("#38BDF8", "#F59E0B", "#A78BFA", "#34D399",
                 "#F472B6", "#FB7185", "#A3E635", "#2DD4BF")
MAX_PHOTO_PIXELS = 24_000_000


@st.cache_resource(show_spinner=False)
def get_models():
    from models import Models
    return Models()


@st.cache_resource(show_spinner="📷 Getting the selected camera and speech models ready…")
def prepare_models(multilingual, camera, microphone):
    models = get_models()
    models.warmup(multilingual=multilingual, camera=camera, microphone=microphone)
    return models


@st.cache_resource
def get_worker():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")


def analyze_window(models, frame, audio, group, language, face_preview):
    start = monotonic()
    options = {"group": group, "language": language}
    if face_preview is not None:
        options["on_face"] = lambda analysis: face_preview.set_result((analysis, monotonic() - start))
    analysis = models.analyze(frame, audio, **options)
    return analysis, monotonic() - start


def missing_signal_message(source, face_activity, speech_activity, errors=None):
    errors = errors or {}
    if source in errors:
        return "Analysis failed for this signal. See Model errors for details."
    if source in ("voice", "text") and "transcript" in errors:
        return "Speech could not be verified. See Model errors for details."
    if source == "face":
        if face_activity == "No face detected":
            return "Move into the camera frame and face the camera."
        if face_activity == "Multiple faces detected":
            return "Keep one face in view or switch to Group mode."
        if face_activity == "Camera unavailable":
            return "No camera input in this window. Check your selected device."
    elif speech_activity == "Speech analysis in progress":
        return "Processing speech in the selected language."
    elif speech_activity == "Microphone unavailable":
        return "No microphone input in this window. Check your selected device."
    elif speech_activity == "No speech detected":
        return "No clear speech detected in this window. Speak clearly near the microphone."
    elif speech_activity == "Speech not confirmed":
        if source == "voice":
            return "Sound was detected, but no clear speech was confirmed. Speech emotion was skipped."
        return "Too little context to judge sentiment. Try a short, complete sentence."
    elif speech_activity == "Selected language not confirmed":
        return "Speak a clear sentence in the selected language or change Spoken language."
    elif source == "text" and speech_activity == "Speech detected":
        return "Too little context to judge sentiment. Try a short, complete sentence."
    return "No usable input for this signal."


def display_result(scores, transcript="", face_activity="", speech_activity="", errors=None, compact=False):
    fused = fuse(scores)
    with st.container(key="result-overview"):
        outcome, uncertainty, coverage = st.columns([1.4, 1, 1] if compact else 3, gap="small")
        outcome.metric("Combined result", fused.label.capitalize())
        uncertainty.metric("Uncertainty", f"{fused.uncertainty:.0%}")
        coverage.metric("Signals used", f"{len(fused.contributions)} of 3")
    if fused.reasons:
        st.warning("**Why the result is Uncertain**\n\n" + "\n\n".join(fused.reasons))

    panels = [st.container(border=True) for _ in MODALITIES] if compact else st.columns(3)
    for column, (key, title) in zip(panels, MODALITIES.items()):
        with column:
            st.subheader(title, anchor=False)
            distribution = scores.get(key, {})
            if distribution:
                best = max(distribution, key=distribution.get)
                label = DISPLAY_LABELS.get(best, best.capitalize())
                st.write(f"**{label}** · {distribution[best]:.0%} model score")
                if key == "face":
                    alternatives = sorted(distribution, key=distribution.get, reverse=True)
                    if len(alternatives) > 1:
                        second = alternatives[1]
                        if distribution[best] - distribution[second] < FACE_CLOSE_SCORE_GAP:
                            alternative = DISPLAY_LABELS.get(second, second.capitalize())
                            st.caption(f"Close match: {alternative} ({distribution[second]:.0%}).")
                    with st.expander("All facial expression scores"):
                        for value in alternatives:
                            name = DISPLAY_LABELS.get(value, value.capitalize())
                            st.progress(distribution[value], text=f"{name} · {distribution[value]:.0%}")
            else:
                st.write(missing_signal_message(key, face_activity, speech_activity, errors))
            if key in fused.contributions:
                st.caption(f"Share of combined result · {fused.contributions[key]:.0%}")

    if face_activity or speech_activity:
        st.caption(" · ".join(filter(None, (face_activity, speech_activity))))
    if transcript:
        st.subheader("Transcript", anchor=False)
        st.text(transcript)

    if fused.scores:
        with st.expander("See the combined scores"):
            for label, score in fused.scores.items():
                st.progress(min(1.0, max(0.0, score)), text=f"{label.capitalize()} · {score:.0%}")
    if errors:
        with st.expander("Model errors", expanded=True):
            for source, error in errors.items():
                st.text(f"{source.capitalize()} · {error}")


def demo():
    scenario = st.selectbox(
        "Choose an example",
        ["Face, voice, and words agree", "Face and voice tell different stories", "No input available"],
    )
    if scenario == "Face, voice, and words agree":
        signals = {
            "face": {"happy": 0.89, "neutral": 0.08, "sad": 0.02, "surprise": 0.01},
            "voice": {"hap": 0.82, "neu": 0.08, "ang": 0.03, "sad": 0.07},
            "text": {"positive": 0.95, "negative": 0.05},
        }
        transcript = "I really enjoyed presenting my project today."
    elif scenario == "Face and voice tell different stories":
        signals = {
            "face": {"happy": 0.96, "neutral": 0.04},
            "voice": {"ang": 0.94, "neu": 0.06},
            "text": {"positive": 0.50, "negative": 0.50},
        }
        transcript = "Well, that was something."
    else:
        signals, transcript = {}, ""
    st.caption("These examples use preset scores.")
    display_result(signals, transcript)


def session_csv(summary):
    output = StringIO(newline="")
    writer = csv.writer(output)
    columns = [
        "Signal", "Prediction", "Windows with prediction", "Windows with signal",
        "Completed windows", "Percent of windows with signal",
    ]
    people = summary["people"]
    signals = [(MODALITIES[source], counts) for source, counts in summary["labels"].items()]
    if people is None:
        writer.writerow(columns)
        rows = [([], title, counts) for title, counts in signals]
    else:
        writer.writerow(["Scope", *columns])
        rows = [(["Room"], title, counts) for title, counts in signals]
        rows += [
            ([f"Person {person}"], MODALITIES["face"], counts)
            for person, counts in sorted(people.items())
        ]
    for scope, title, counts in rows:
        total = counts.total()
        if not total:
            writer.writerow([*scope, title, "No usable results", 0, 0, summary["windows"], ""])
            continue
        for label, count in counts.most_common():
            writer.writerow([
                *scope, title, DISPLAY_LABELS.get(label, label.capitalize()),
                count, total, summary["windows"], f"{count / total * 100:.1f}",
            ])
    return output.getvalue().encode("utf-8-sig")


def display_counts(counts, windows, source):
    if not counts:
        st.write("No usable results")
        return
    ranked = counts.most_common()
    best, count = ranked[0]
    total = counts.total()
    tied = len(ranked) > 1 and ranked[1][1] == count
    label = DISPLAY_LABELS.get(best, best.capitalize())
    st.write("**Most frequent: Mixed**" if tied else f"**Most frequent: {label}**")
    st.caption(f"{total} of {windows} completed windows had this signal.")
    # Include supported labels that never won a window as 0%.
    labels = dict.fromkeys((*SUMMARY_LABELS[source], *counts))
    rows = []
    for value in sorted(labels, key=lambda item: -counts[item]):
        hits = counts[value]
        label = DISPLAY_LABELS.get(value, value.capitalize())
        color = SUMMARY_COLORS.get(label, SUMMARY_COLORS["Neutral"])
        percent = hits / total * 100
        title = escape(label)
        rows.append(
            '<div class="moodlens-chart-row">'
            f'<div class="moodlens-chart-label"><span><i style="--bar-color:{color}"></i>{title}</span>'
            f'<span><strong>{percent:.1f}%</strong> <small>({hits}/{total})</small></span></div>'
            f'<div class="moodlens-chart-track" role="meter" aria-label="{title}" aria-valuemin="0" '
            f'aria-valuemax="100" aria-valuenow="{percent:.1f}">'
            f'<div class="moodlens-chart-fill" style="--bar-color:{color};width:{percent:.4f}%"></div></div>'
            '</div>'
        )
    st.html('<div class="moodlens-chart">' + "".join(rows) + '</div>')


def display_session_summary(summary):
    st.subheader("Session summary", anchor=False)
    windows = summary["windows"]
    if not windows:
        st.info("Capture stopped before an analysis window completed.")
        return
    unit = "window" if windows == 1 else "windows"
    st.caption(
        f"{windows} analyzed {unit}. Each bar shows how often a label was the top prediction "
        "in windows where that signal was available."
    )
    if summary["people"] is not None:
        st.markdown("**Facial expressions by person**")
        if not summary["people"]:
            st.write("No usable face results")
        for person, counts in sorted(summary["people"].items()):
            with st.container(key=f"person-card-{person}", border=True):
                with st.expander(f"Person {person}", expanded=True):
                    display_counts(counts, windows, "face")
        st.markdown("**Room audio and transcript**")
    signals = summary["labels"]
    if "face" in signals:
        st.markdown(f"**{MODALITIES['face']}**")
        display_counts(signals["face"], windows, "face")
    for column, source in zip(st.columns(2), ("voice", "text")):
        with column:
            st.markdown(f"**{MODALITIES[source]}**")
            display_counts(signals[source], windows, source)
    st.download_button(
        "Download summary as CSV", session_csv(summary),
        file_name="moodlens-session-summary.csv", mime="text/csv", on_click="ignore",
    )


def person_color(person):
    return PERSON_COLORS[(person - 1) % len(PERSON_COLORS)]


def draw_person_box(preview, person, box):
    x, y, width, height = box
    color = tuple(bytes.fromhex(person_color(person)[1:])[::-1])
    cv2.rectangle(preview, (x, y), (x + width, y + height), color, 2)
    label = f"Person {person}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (label_width, label_height), baseline = cv2.getTextSize(label, font, 0.52, 1)
    label_y = max(label_height + 5, y - 6)
    label_x = max(0, min(x, preview.shape[1] - label_width - 8))
    cv2.rectangle(
        preview, (label_x, label_y - label_height - 4),
        (label_x + label_width + 8, label_y + baseline), color, cv2.FILLED,
    )
    cv2.putText(preview, label, (label_x + 4, label_y), font, 0.52, (20, 20, 20), 1, cv2.LINE_AA)


def update_group_window(capture, analysis):
    tracker = capture["tracker"]
    ids = tracker.update([box for box, _ in analysis.faces])
    people = {}
    preview = analysis.frame.copy() if analysis.frame is not None else None
    for person, (box, scores) in zip(ids, analysis.faces, strict=True):
        if person is None:
            continue
        people[person] = scores
        if preview is not None:
            draw_person_box(preview, person, box)
    capture["group_window"] = people, preview


def display_person_card(person, scores):
    best = max(scores, key=scores.get)
    label = DISPLAY_LABELS.get(best, best.capitalize())
    with st.container(key=f"person-card-{person}", border=True):
        st.markdown(f"**Person {person}**")
        st.write(f"{label} · {scores[best]:.0%} model score")
        with st.expander("All expression scores"):
            for value in sorted(scores, key=scores.get, reverse=True):
                name = DISPLAY_LABELS.get(value, value.capitalize())
                st.progress(scores[value], text=f"{name} · {scores[value]:.0%}")


def display_group_window(analysis, people):
    st.markdown("**Facial expressions by person**")
    st.caption(analysis.face_activity)
    if not people:
        st.write(missing_signal_message("face", analysis.face_activity, analysis.speech_activity, analysis.errors))
    if len(analysis.faces) > len(people):
        st.info("More faces were detected than the selected participant count. Set a higher count before starting a new session.")
    for person, scores in sorted(people.items()):
        display_person_card(person, scores)

    st.subheader("Room audio and transcript", anchor=False)
    st.caption(analysis.speech_activity)
    for column, source in zip(st.columns(2), ("voice", "text")):
        scores = analysis.scores.get(source, {})
        with column:
            st.markdown(f"**{MODALITIES[source]}**")
            if scores:
                best = max(scores, key=scores.get)
                label = DISPLAY_LABELS.get(best, best.capitalize())
                st.write(f"{label} · {scores[best]:.0%} model score")
            else:
                st.write(missing_signal_message(source, analysis.face_activity, analysis.speech_activity, analysis.errors))
    if analysis.transcript:
        st.markdown("**Transcript**")
        st.text(analysis.transcript)
    if analysis.errors:
        with st.expander("Model errors", expanded=True):
            for source, error in analysis.errors.items():
                st.text(f"{source.capitalize()} · {error}")


def new_capture(participant_count, language):
    return {
        "buffer": MediaBuffer(), "playing": False, "generation": 0, "job": None,
        "result": None, "error": None, "submitted_at": 0.0, "updated_at": None, "summary": None,
        "group": participant_count is not None, "participant_count": participant_count,
        "language": language,
        "tracker": None, "group_window": None, "partial_shown": False,
    }


def display_live_status(capture, playing, connecting, now):
    if connecting:
        label, color = "Connecting", "blue"
    elif not playing:
        label, color = ("Ready", "gray") if capture["summary"] is None else ("Stopped", "gray")
    elif capture["error"]:
        label, color = "Analysis error", "red"
    elif capture["job"] is not None:
        label = "Analyzing speech" if capture["language"] != "en" else "Analyzing"
        color = "violet"
    else:
        label, color = "Capturing", "green"
    st.badge(label, color=color)
    if playing and capture["result"] is not None:
        age = max(0, round(now - capture["updated_at"]))
        unit = "second" if age == 1 else "seconds"
        st.caption(f"Last updated {age} {unit} ago")


def publish_window(capture, result, now, complete):
    analysis, _ = result
    capture["result"] = result
    capture["updated_at"] = now
    capture["error"] = None
    if capture["group"] and not capture["partial_shown"]:
        update_group_window(capture, analysis)
    if not complete:
        capture["partial_shown"] = True
        return

    summary = capture["summary"]
    summary["windows"] += 1
    for source, counts in summary["labels"].items():
        distribution = analysis.scores.get(source)
        if distribution:
            counts[max(distribution, key=distribution.get)] += 1
    if capture["group"]:
        people, _ = capture["group_window"]
        for person, scores in people.items():
            summary["people"].setdefault(person, Counter())[max(scores, key=scores.get)] += 1



def monitor(context, capture, models, status_slot, preview_slot):
    if current_account() is None:
        st.rerun(scope="app")
    playing = context.state.playing
    now = monotonic()
    job = capture["job"]
    if job is not None:
        future, generation, face_preview = job
        belongs_to_session = capture["playing"] and generation == capture["generation"]
        if future.done():
            capture["job"] = None
            if belongs_to_session:
                try:
                    result = future.result()
                except Exception as exc:
                    capture["error"] = str(exc)
                else:
                    publish_window(capture, result, now, complete=True)
        elif belongs_to_session and face_preview is not None and face_preview.done():
            if not playing:
                publish_window(capture, face_preview.result(), now, complete=True)
            elif capture["result"] is None:
                publish_window(capture, face_preview.result(), now, complete=False)

    if playing != capture["playing"]:
        capture["playing"] = playing
        capture["generation"] += 1
        capture["result"] = None
        capture["updated_at"] = None
        capture["error"] = None
        capture["submitted_at"] = now
        if playing:
            group = capture["group"]
            sources = ("voice", "text") if group else MODALITIES
            capture["tracker"] = FaceTracks(capture["participant_count"]) if group else None
            capture["group_window"] = None
            capture["summary"] = {
                "windows": 0, "labels": {source: Counter() for source in sources},
                "people": {} if group else None,
            }
        else:
            capture["buffer"].clear()
            if capture["job"] is not None:
                capture["job"][0].cancel()

    if playing and capture["job"] is None and now - capture["submitted_at"] >= WINDOW_SECONDS:
        frame, audio = capture["buffer"].snapshot()
        capture["submitted_at"] = now
        if frame is not None or audio is not None:
            preview_before_speech = capture["language"] != "en" and frame is not None and audio is not None
            face_preview = Future() if preview_before_speech else None
            future = get_worker().submit(
                analyze_window, models, frame, audio, capture["group"], capture["language"], face_preview,
            )
            capture["job"] = (future, capture["generation"], face_preview)
            capture["partial_shown"] = False

    connecting = getattr(context.state, "signalling", False) and not playing
    with status_slot.container():
        display_live_status(capture, playing, connecting, now)

    if playing and capture["group"] and capture["result"] is not None:
        _, preview = capture["group_window"]
        if preview is not None:
            preview_slot.image(
                preview, channels="BGR", output_format="PNG",
                caption="Analyzed frame · match box colors to the results",
            )
        else:
            preview_slot.empty()
    else:
        preview_slot.empty()

    display_live_results(capture, playing, connecting, now)


def display_live_results(capture, playing, connecting, now):
    if connecting:
        st.info("Connecting to the selected devices.")
        return
    if not playing:
        if capture["summary"] is None:
            st.info("Select START and grant browser access to the selected devices.")
        else:
            display_session_summary(capture["summary"])
        return
    if capture["error"]:
        st.error(f"Analysis failed. {capture['error']}")
        return

    if capture["job"] is not None and capture["language"] != "en":
        language = SPEECH_LANGUAGES[capture["language"]]
        elapsed = int(now - capture["submitted_at"])
        st.info(f"Processing {language} speech · {elapsed} s. The transcript appears when this window finishes.")
        if capture["result"] is None:
            return

    if capture["result"] is None:
        text = "Analyzing a window." if capture["job"] else "Collecting media."
        st.info(text)
        return

    analysis, duration = capture["result"]
    if capture["job"] is not None and capture["partial_shown"]:
        st.caption(f"Face result ready · {duration:.2f} s")
    else:
        st.caption(f"Processing time · {duration:.2f} s")
    if capture["group"]:
        people, _ = capture["group_window"]
        display_group_window(analysis, people)
    else:
        display_result(
            analysis.scores, analysis.transcript, analysis.face_activity,
            analysis.speech_activity, analysis.errors, compact=True,
        )


def live():
    mode_column, device_settings = st.columns([1, 2], gap="medium")
    group = mode_column.radio("Analysis mode", ["One person", "Group"], horizontal=True) == "Group"
    participant_count = None
    with device_settings:
        if group:
            participants, devices = st.columns([1, 1.5])
            participant_count = participants.selectbox("People in this session", list(range(2, 9)))
        else:
            devices = st.container()
        source = devices.selectbox("Devices", ["Camera and microphone", "Camera only", "Microphone only"])
    if group:
        st.caption(
            "Choose the number of people before START. Keep roughly the same seats for consistent labels. "
            "Speech and text describe the room’s shared audio."
        )
    language = st.selectbox(
        "Spoken language", list(SPEECH_LANGUAGES), format_func=SPEECH_LANGUAGES.get,
        disabled=source == "Camera only", key="spoken-language",
        help="Choose your spoken language before clicking START.",
    )
    if source == "Camera only":
        language = "en"
    multilingual = language != "en"
    if multilingual:
        st.caption(
            "The transcript and text sentiment use the selected language. Speech emotion is an estimate "
            "from a model developed for English audio. First use downloads the multilingual models."
        )
    try:
        models = prepare_models(multilingual, source != "Microphone only", source != "Camera only")
    except Exception as exc:
        st.error(f"Could not load the models. {exc}")
        if st.button("Retry model loading"):
            st.rerun()
        return
    capture_source = (source, participant_count, language)
    if st.session_state.get("capture_source") != capture_source:
        clear_capture()
        st.session_state.capture = new_capture(participant_count, language)
        st.session_state.capture_source = capture_source
    capture = st.session_state.capture
    with st.container(key="live-workspace"):
        left, right = st.columns([1, 1.15], gap="medium")
        with left, st.container(key="live-camera"):
            st.subheader("Camera & audio", anchor=False)
            status_slot = st.empty()
            context = capture_controls(source, participant_count, capture)
            preview_slot = st.empty()
        with right, st.container(key="live-results"):
            st.subheader("Results", anchor=False)
            runner = st.fragment(monitor, run_every=1.0) if context.state.playing else monitor
            runner(context, capture, models, status_slot, preview_slot)


def capture_controls(source, participant_count, capture):
    return webrtc_streamer(
        key=f"capture-{source}-{participant_count}-{capture['language']}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}}
            if source != "Microphone only" else False,
            "audio": source != "Camera only",
        },
        video_frame_callback=capture["buffer"].receive_video,
        audio_frame_callback=capture["buffer"].receive_audio,
        video_html_attrs={"autoPlay": True, "controls": False, "muted": True, "playsInline": True},
        audio_html_attrs={"autoPlay": True, "controls": False, "muted": True},
        async_processing=False,
    )


def decode_photo(content):
    with Image.open(BytesIO(content)) as uploaded:
        if uploaded.format not in ("JPEG", "PNG"):
            raise ValueError("Choose a JPG or PNG photo.")
        if uploaded.width * uploaded.height > MAX_PHOTO_PIXELS:
            raise ValueError("Choose a photo that is 24 megapixels or smaller.")
        photo = ImageOps.exif_transpose(uploaded).convert("RGB")
    photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)


def clear_photo():
    st.session_state.pop("captured_photo", None)
    st.session_state.pop("photo_result", None)


def remember_camera_photo():
    photo = st.session_state.get("photo-camera")
    if photo is not None:
        st.session_state.captured_photo = photo.getvalue()


def photo_analysis():
    source = st.radio(
        "Photo source", ("Upload a photo", "Take a photo"),
        horizontal=True, on_change=clear_photo,
    )
    if source == "Upload a photo":
        upload = st.file_uploader("Choose a JPG or PNG", type=("jpg", "jpeg", "png"))
        content = upload.getvalue() if upload is not None else None
    else:
        content = st.session_state.get("captured_photo")
        if content is None:
            st.info(
                "When you see the camera preview, click **Take Photo**. "
                "If your browser asks to use the camera, select **Allow**."
            )
            with st.expander("Camera preview missing?"):
                st.write(
                    "Open the site controls beside the browser address, set Camera to Allow, "
                    "then reload this page. If another app is using the webcam, close it and try again."
                )
            st.camera_input("Take a photo", key="photo-camera", on_change=remember_camera_photo)
        else:
            st.button("Retake photo", on_click=clear_photo)

    if content is None:
        st.session_state.pop("photo_result", None)
        return

    digest = sha256(content).digest()
    cached = st.session_state.get("photo_result")
    image_slot = st.empty()
    if cached is None or cached[0] != digest:
        st.session_state.pop("photo_result", None)
        try:
            frame = decode_photo(content)
        except ValueError as exc:
            st.error(str(exc))
            return
        except (OSError, Image.DecompressionBombError):
            st.error("This photo could not be opened. Try a different JPG or PNG.")
            return

        image_slot.image(frame, channels="BGR", width=720, caption="Selected photo")
        try:
            with st.spinner("Analyzing facial expressions…"):
                models = prepare_models(False, True, False)
                analysis = models.analyze(frame, None, group=True)
        except Exception as exc:
            st.error(f"Could not analyze this photo. {exc}")
            return
        preview = frame.copy()
        for person, (box, _) in enumerate(analysis.faces, 1):
            draw_person_box(preview, person, box)
        cached = (digest, preview, analysis)
        st.session_state.photo_result = cached

    _, preview, analysis = cached
    image_slot.image(preview, channels="BGR", width=720, caption="Analyzed photo", output_format="PNG")
    st.subheader("Photo summary", anchor=False)
    if analysis.errors.get("face"):
        st.error(f"Facial analysis failed. {analysis.errors['face']}")
        return
    st.caption(analysis.face_activity)
    if not analysis.faces:
        st.info("Try a well-lit photo with each face looking toward the camera.")
        return
    if len(analysis.faces) > len(PERSON_COLORS):
        apply_person_styles(range(len(PERSON_COLORS) + 1, len(analysis.faces) + 1))
    for person, (_, scores) in enumerate(analysis.faces, 1):
        display_person_card(person, scores)


def open_page(page):
    st.session_state.dashboard_page = page


def home():
    with st.container(key="home-intro"):
        st.title(APP_TITLE, anchor=False)
        st.write(
            "See how facial expressions, tone of voice, and spoken words "
            "contribute to a combined result."
        )
    example, capture, photo = st.columns(3)
    with example:
        st.subheader("Try a sample", anchor=False)
        st.write("See what happens when clues agree, point in different directions, or are missing.")
        st.button(
            "Open sample scenarios", key="home-sample", on_click=open_page, args=("Sample Scenarios",),
        )
    with capture:
        st.subheader("Run live analysis", anchor=False)
        st.write("Use your camera and microphone. Select STOP to see the session summary.")
        st.button(
            "Open live analysis", type="primary", on_click=open_page, args=("Live Analysis",),
        )
    with photo:
        st.subheader("Analyze a photo", anchor=False)
        st.write("Upload a picture or take one with your camera to see facial-expression results.")
        st.button("Open photo analysis", key="home-photo", on_click=open_page, args=("Photo Analysis",))


def apply_person_styles(people):
    styles = "".join(
        f".st-key-person-card-{person} {{border-left: 0.35rem solid {person_color(person)};"
        f"background: color-mix(in srgb, {person_color(person)} 10%, transparent);}}"
        for person in people
    )
    st.html(f"<style>{styles}</style>")


def open_auth_view(view):
    st.session_state.auth_view = view
    st.session_state.pop("new_recovery_code", None)


def username_input():
    return st.text_input("Username", max_chars=MAX_USERNAME_LENGTH, autocomplete="username")


def password_input(label, autocomplete):
    return st.text_input(
        label, type="password", max_chars=MAX_PASSWORD_LENGTH, autocomplete=autocomplete,
    )


def new_password_inputs():
    st.caption(f"Use at least {MIN_PASSWORD_LENGTH} characters.")
    password = password_input("New password", "new-password")
    confirmation = password_input("Confirm new password", "new-password")
    return password, confirmation


def show_recovery_code(code):
    st.subheader("Save your recovery code", anchor=False)
    st.write("Keep this code somewhere private. You’ll need it if you forget your password.")
    st.code(code, language=None)


def sign_in_form():
    st.title("Sign in to MoodLens", anchor=False)
    with st.form("local-sign-in", clear_on_submit=True):
        username = username_input()
        password = password_input("Password", "current-password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if submitted:
        now = monotonic()
        if now < st.session_state.get("next_login_attempt", 0):
            st.warning("Wait a few seconds before trying again.")
        else:
            try:
                account = read_account(username)
                if verify_password(account, password):
                    st.session_state.auth_session = account.username, account.salt
                    st.rerun()
                st.session_state.next_login_attempt = now + 3
                st.error("Check your username and password and try again.")
            except (DatabaseError, ValueError):
                st.error("MoodLens could not open its local account store.")
    st.button("Forgot password?", type="tertiary", on_click=open_auth_view, args=("reset",))
    st.button("New user? Create an account", on_click=open_auth_view, args=("signup",), width="stretch")


def registration_form(reset):
    st.title("Reset your password" if reset else "Create an account", anchor=False)
    if reset:
        st.write("Enter the recovery code you saved when you signed up or generated in Account.")
    with st.form("local-reset" if reset else "local-signup", clear_on_submit=True):
        username = username_input()
        recovery = password_input("Recovery code", "off") if reset else ""
        password, confirmation = new_password_inputs()
        submitted = st.form_submit_button(
            "Reset password" if reset else "Sign up", type="primary", width="stretch",
        )
    if submitted:
        try:
            if password != confirmation:
                raise ValueError("The new passwords did not match.")
            code = reset_password(username, recovery, password) if reset else create_account(username, password)
        except ValueError as exc:
            st.error(str(exc))
        except DatabaseError:
            st.error("MoodLens could not save your local account. Try again.")
        else:
            if reset:
                st.session_state.pop("next_login_attempt", None)
            st.session_state.new_recovery_code = code
            st.rerun()
    if reset:
        with st.expander("I don’t have a recovery code"):
            st.write("On the computer where you run MoodLens, open its project in Antigravity and run:")
            st.code(r".\.venv\Scripts\python.exe local_login.py --reset", language="powershell")
            st.caption("Enter your username to set a new password and get a new recovery code.")
    st.button("Back to sign in", type="tertiary", on_click=open_auth_view, args=("signin",))


def sign_in():
    with st.container(key="access-layout"):
        form, intro = st.columns([1, 1.2], gap="medium", vertical_alignment="center")
        with form, st.container(key="login-panel"):
            view = st.session_state.get("auth_view", "signin")
            code = st.session_state.get("new_recovery_code")
            if code:
                st.success("Password reset." if view == "reset" else "Your MoodLens account is ready.")
                show_recovery_code(code)
                st.button(
                    "Continue to sign in", type="primary", width="stretch",
                    on_click=open_auth_view, args=("signin",),
                )
            elif view in ("signup", "reset"):
                registration_form(reset=view == "reset")
            else:
                sign_in_form()
        with intro, st.container(key="access-intro"):
            with st.container(key="mascot-stage"):
                st.image(str(TOOLBAR / "moodlens.png"), width=105)
            st.header(BRAND, anchor=False)
            st.markdown(f"**{APP_TITLE}**")
            st.write("See how a facial expression, tone of voice, and spoken words contribute to a combined result.")
            st.html("""
                <ul class="access-features" aria-label="Ways to use MoodLens">
                  <li>Live camera and microphone analysis</li>
                  <li>Photo analysis</li>
                  <li>Interactive sample scenarios</li>
                </ul>
            """)


def current_account():
    session = st.session_state.get("auth_session")
    if session is None:
        return None
    username, salt = session
    try:
        account = read_account(username)
    except (DatabaseError, ValueError):
        return None
    return account if account is not None and account.salt == salt else None


def account_page(account):
    st.title("Account", anchor=False)
    st.text(f"Signed in as {account.username}")
    st.button("Sign out", on_click=sign_out)

    with st.container(key="account-settings"):
        with st.form("change-password", clear_on_submit=True):
            st.subheader("Change password", anchor=False)
            current = password_input("Current password", "current-password")
            password, confirmation = new_password_inputs()
            submitted = st.form_submit_button("Change password", type="primary")
        if submitted:
            try:
                if password != confirmation:
                    raise ValueError("The new passwords did not match.")
                updated = change_password(account, current, password)
            except ValueError as exc:
                st.error(str(exc))
            except DatabaseError:
                st.error("MoodLens could not save your password. Try again.")
            else:
                st.session_state.auth_session = updated.username, updated.salt
                st.success("Your password was changed.")

        with st.form("recovery-code", clear_on_submit=True):
            st.subheader("Password recovery", anchor=False)
            if account.recovery_digest is None:
                st.write("Save a recovery code now so you can reset your password if you forget it.")
            else:
                st.write("Save the new code privately. It replaces the previously issued code.")
            current = password_input("Confirm current password", "current-password")
            generate = st.form_submit_button("Generate recovery code")
        if generate:
            try:
                recovery = rotate_recovery_code(account, current)
            except ValueError as exc:
                st.error(str(exc))
            except DatabaseError:
                st.error("MoodLens could not save a new recovery code. Try again.")
            else:
                show_recovery_code(recovery)


def clear_capture():
    capture = st.session_state.pop("capture", None)
    st.session_state.pop("capture_source", None)
    if capture is not None:
        capture["buffer"].clear()
        if capture["job"] is not None:
            capture["job"][0].cancel()


def sign_out():
    clear_capture()
    st.session_state.clear()


st.set_page_config(
    page_title=BRAND, page_icon=str(TOOLBAR / "moodlens.png"),
    layout="wide", initial_sidebar_state="auto",
)
st.html(TOOLBAR / "dashboard.css")
account = current_account()
if account is None:
    if "auth_session" in st.session_state:
        sign_out()
    sign_in()
    st.stop()

apply_person_styles(range(1, len(PERSON_COLORS) + 1))
page = st.session_state.get("dashboard_page", "Home")
with st.sidebar:
    with st.container(key="moodlens-brand"):
        icon, name = st.columns([1, 3], vertical_alignment="center")
        icon.image(str(TOOLBAR / "moodlens.png"), width=48)
        name.header(BRAND, anchor=False)
    with st.container(key="moodlens-nav"):
        for option in PAGES:
            st.button(
                option, key=f"nav-{option}", width="stretch",
                type="primary" if page == option else "secondary",
                on_click=open_page, args=(option,),
            )

toolbar = st.components.v2.component(
    "emotion_dashboard_toolbar",
    html=(TOOLBAR / "toolbar.html").read_text(encoding="utf-8"),
    css=(TOOLBAR / "toolbar.css").read_text(encoding="utf-8"),
    js=(TOOLBAR / "toolbar.js").read_text(encoding="utf-8"),
)
toolbar(key="dashboard_tools")

if page != "Live Analysis":
    clear_capture()
if page != "Photo Analysis":
    clear_photo()

if page == "Home":
    home()
elif page == "Live Analysis":
    st.title(page, anchor=False)
    st.caption("After the first result appears, click STOP when you’re ready to see the session summary.")
    live()
    with st.expander("What facial expressions can MoodLens recognize?"):
        st.write(f"The face model has seven labels: {FACE_CLASSES}.")
        st.write("For a clearer result, face the camera in even lighting and keep one face in view.")
        st.caption("The scores estimate visible expressions. Lighting, camera angle, and subtle expressions can affect them.")
elif page == "Photo Analysis":
    st.title(page, anchor=False)
    st.caption("Upload or take a photo to see facial-expression results beneath the image.")
    photo_analysis()
    st.caption("Model scores estimate visible facial expressions. Lighting and camera angle can affect them.")
elif page == "Account":
    account_page(account)
else:
    st.title(page, anchor=False)
    demo()
if page in ("Sample Scenarios", "Live Analysis"):
    st.caption("Model scores describe observable signals. Uncertainty is a heuristic on a 0–100% scale.")
