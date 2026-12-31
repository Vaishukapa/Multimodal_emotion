"""Run the four pre-trained checkpoints locally through PyTorch."""

from dataclasses import dataclass, field, replace
from functools import cached_property
import re
from threading import Lock

import cv2
from huggingface_hub import hf_hub_download
from peft import PeftModel
import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModelForAudioClassification,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from face_tracks import Box
from media import SAMPLE_RATE, prepare_speech

FACE_MODEL = "trpakov/vit-face-expression"
VOICE_MODEL = "superb/wav2vec2-base-superb-er"
ASR_MODEL = "openai/whisper-tiny.en"
TEXT_MODEL = "textattack/bert-base-uncased-SST-2"
MULTILINGUAL_ASR_MODEL = "openai/whisper-small"
INDIC_ASR_ADAPTER = "rudra11/vaakku-whisper-small"
INDIC_ASR_REVISION = "845a596a8a6f3af353e1f338a1e1254c98fc8f7c"
INDIC_TEXT_MODEL = "kumar2708rohit/indic-sentiment-model"
INDIC_TEXT_REVISION = "6c7a4257f77d2d6de5e44580d81422e2c3f337dc"
CONTEXT_FREE_WORDS = frozenset(
    "a an the and or but so that this to of for from with in on is i you we they he she it um uh er hmm".split()
)
INDIC_SCRIPT_RANGES = {
    "te": (0x0C00, 0x0C7F), "ta": (0x0B80, 0x0BFF),
    "kn": (0x0C80, 0x0CFF), "hi": (0x0900, 0x097F),
}


def has_sentiment_context(transcript: str) -> bool:
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", transcript.casefold())
    return any(word not in CONTEXT_FREE_WORDS for word in words)


@dataclass
class Analysis:
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    transcript: str = ""
    face_activity: str = "Camera unavailable"
    speech_activity: str = "Microphone unavailable"
    errors: dict[str, str] = field(default_factory=dict)
    faces: list[tuple[Box, dict[str, float]]] = field(default_factory=list)
    frame: np.ndarray | None = None


class Models:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.lock = Lock()
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError(f"Could not load the face detector at {cascade_path}")

    @cached_property
    def face(self):
        processor = AutoImageProcessor.from_pretrained(FACE_MODEL, use_fast=False)
        model = AutoModelForImageClassification.from_pretrained(FACE_MODEL, use_safetensors=True)
        return processor, model.to(self.device).eval()

    @cached_property
    def voice(self):
        extractor = AutoFeatureExtractor.from_pretrained(VOICE_MODEL)
        model = AutoModelForAudioClassification.from_pretrained(VOICE_MODEL)
        return extractor, model.to(self.device).eval()

    @cached_property
    def whisper(self):
        return self.load_whisper(ASR_MODEL)

    @cached_property
    def multilingual_whisper(self):
        processor, model = self.load_whisper(MULTILINGUAL_ASR_MODEL)
        adapted = PeftModel.from_pretrained(model, INDIC_ASR_ADAPTER, revision=INDIC_ASR_REVISION)
        return processor, adapted.merge_and_unload().eval()

    def load_whisper(self, checkpoint):
        processor = WhisperProcessor.from_pretrained(checkpoint)
        model = WhisperForConditionalGeneration.from_pretrained(checkpoint, use_safetensors=True)
        return processor, model.to(self.device).eval()

    @cached_property
    def text(self):
        tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(
            TEXT_MODEL,
            revision="205ffbd1bc5c5b89802266f4948a601f53556b00",
            use_safetensors=True,
        )
        return tokenizer, model.to(self.device).eval()

    @cached_property
    def indic_text(self):
        tokenizer_file = hf_hub_download(
            INDIC_TEXT_MODEL, "tokenizer.json", revision=INDIC_TEXT_REVISION,
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_file, unk_token="[UNK]", sep_token="[SEP]",
            pad_token="[PAD]", cls_token="[CLS]", mask_token="[MASK]",
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            INDIC_TEXT_MODEL, revision=INDIC_TEXT_REVISION, use_safetensors=True,
        )
        return tokenizer, model.to(self.device).eval()

    def warmup(self, multilingual=False, camera=True, microphone=True):
        names = ["face"] if camera else []
        if microphone:
            names.extend(("voice", "multilingual_whisper", "indic_text") if multilingual else
                         ("voice", "whisper", "text"))
        with self.lock:
            for name in names:
                print(f"Loading {name} on {self.device} ...", flush=True)
                getattr(self, name)

    def classify(self, model, inputs, labels=None):
        prediction = model(**inputs.to(self.device)).logits[0].float().softmax(dim=-1)
        labels = model.config.id2label if labels is None else labels
        return {labels[i].lower(): value for i, value in enumerate(prediction.tolist())}

    def analyze_face(self, frame, result, group):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(55, 55))
        boxes = sorted(tuple(map(int, box)) for box in detected)
        if not boxes:
            result.face_activity = "No face detected"
            return
        if not group and len(boxes) != 1:
            result.face_activity = "Multiple faces detected"
            return
        result.face_activity = "One face detected" if len(boxes) == 1 else f"{len(boxes)} faces detected"
        crops = [
            cv2.cvtColor(frame[y:y + height, x:x + width], cv2.COLOR_BGR2RGB)
            for x, y, width, height in boxes
        ]
        processor, model = self.face
        inputs = processor(images=crops, return_tensors="pt")
        if not group:
            result.scores["face"] = self.classify(model, inputs)
            return
        predictions = model(**inputs.to(self.device)).logits.float().softmax(dim=-1).tolist()
        for box, prediction in zip(boxes, predictions, strict=True):
            scores = {model.config.id2label[i].lower(): value for i, value in enumerate(prediction)}
            result.faces.append((box, scores))
        result.frame = frame

    def analyze_audio(self, waveform, result, language):
        try:
            result.transcript = self.transcribe(waveform, language)
        except Exception as exc:
            result.speech_activity = "Transcription failed"
            result.errors["transcript"] = str(exc)
            return

        # The noise detector can mistake room sounds for speech. Require
        # recognizable words before running either audio-based classifier.
        if not has_sentiment_context(result.transcript):
            result.speech_activity = "Speech not confirmed"
            return
        script = INDIC_SCRIPT_RANGES.get(language)
        if script and not any(
            script[0] <= ord(char) <= script[1] and char.isalpha() for char in result.transcript
        ):
            result.speech_activity = "Selected language not confirmed"
            return

        result.speech_activity = "Speech detected"
        try:
            self.analyze_voice(waveform, result)
        except Exception as exc:
            result.errors["voice"] = str(exc)
        try:
            self.analyze_text(result, language)
        except Exception as exc:
            result.errors["text"] = str(exc)

    def analyze_voice(self, waveform, result):
        extractor, model = self.voice
        inputs = extractor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        result.scores["voice"] = self.classify(model, inputs)

    def transcribe(self, waveform, language):
        processor, model = self.whisper if language == "en" else self.multilingual_whisper
        inputs = processor(
            waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True,
        ).to(self.device)
        if language == "en":
            settings = {"max_new_tokens": 48}
        else:
            settings = {
                "language": language, "task": "transcribe", "num_beams": 1,
                "max_new_tokens": 64, "max_time": 18.0,
            }
        tokens = model.generate(**inputs, condition_on_prev_tokens=False, **settings)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    def analyze_text(self, result, language):
        tokenizer, classifier = self.text if language == "en" else self.indic_text
        text_inputs = tokenizer(result.transcript, truncation=True, max_length=128, return_tensors="pt")
        result.scores["text"] = self.classify(classifier, text_inputs, {0: "negative", 1: "positive"})

    @torch.inference_mode()
    def analyze(self, frame, waveform, group=False, language="en", on_face=None):
        result = Analysis()
        with self.lock:
            if frame is not None:
                try:
                    self.analyze_face(frame, result, group)
                except Exception as exc:
                    result.errors["face"] = str(exc)
            if waveform is not None:
                if frame is not None and on_face is not None:
                    on_face(replace(
                        result, scores=result.scores.copy(), errors=result.errors.copy(),
                        speech_activity="Speech analysis in progress",
                    ))
                result.speech_activity = "No speech detected"
                speech = prepare_speech(waveform)
                if speech is not None:
                    self.analyze_audio(speech, result, language)
        return result


if __name__ == "__main__":
    Models().warmup()
    print("All four checkpoints are available.")
