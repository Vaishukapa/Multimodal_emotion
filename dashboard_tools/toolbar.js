// The recorder lives in the browser and stays available across dashboard pages.
let active = null;
let pending = false;
let message = "";
let render = () => {};

function stopTracks(stream) {
  stream.getTracks().forEach(track => track.stop());
}

function saveVideo(chunks, mimeType) {
  const extension = mimeType.includes("mp4") ? "mp4" : "webm";
  const url = URL.createObjectURL(new Blob(chunks, { type: mimeType || "video/webm" }));
  const file = document.createElement("a");
  file.href = url;
  const timestamp = new Date().toISOString().slice(0, 19).replaceAll(":", "-");
  file.download = `emotion-analysis-demo-${timestamp}.${extension}`;
  document.body.append(file);
  file.click();
  file.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

function stopRecording() {
  if (active && active.state !== "inactive") {
    active.stop();
  }
}

async function startRecording(includeMic) {
  let screen = null;
  let microphone = null;
  pending = true;
  message = "Choose the tab, window, or screen to share.";
  render();
  try {
    screen = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
    if (includeMic) {
      message = "Allow microphone access to include narration.";
      render();
      microphone = await navigator.mediaDevices.getUserMedia({ audio: true });
    }
    const [videoTrack] = screen.getVideoTracks();
    if (videoTrack.readyState === "ended") {
      throw new Error("Screen sharing ended before recording started.");
    }
    const stream = new MediaStream([...screen.getTracks(), ...(microphone?.getAudioTracks() ?? [])]);
    const recorder = new MediaRecorder(stream);
    const chunks = [];
    let failed = false;
    recorder.addEventListener("dataavailable", event => {
      if (event.data.size) chunks.push(event.data);
    });
    recorder.addEventListener("error", () => {
      failed = true;
      message = "The browser could not finish recording.";
      stopRecording();
    });
    recorder.addEventListener("stop", () => {
      try {
        if (!failed && chunks.length) {
          saveVideo(chunks, recorder.mimeType || chunks[0].type);
          message = "Video sent to your browser downloads.";
        } else if (!failed) {
          message = "No video was captured.";
        }
      } catch {
        message = "The browser could not download the recording.";
      } finally {
        stopTracks(stream);
        active = null;
        render();
      }
    });
    videoTrack.addEventListener("ended", stopRecording, { once: true });
    recorder.start(1_000);
    active = recorder;
    message = "Recording. Use Stop recording to save the video.";
  } catch (error) {
    if (screen) stopTracks(screen);
    if (microphone) stopTracks(microphone);
    if (screen && includeMic && !microphone) {
      message = "Microphone unavailable. Allow access or untick Include microphone and retry.";
    } else if (error.name === "NotAllowedError") {
      message = "Screen sharing was cancelled or permission was denied.";
    } else {
      message = "Could not start recording. Try Microsoft Edge or Chrome.";
    }
  } finally {
    pending = false;
    render();
  }
}

export default function ({ parentElement }) {
  const printButton = parentElement.querySelector(".print");
  const recordButton = parentElement.querySelector(".record");
  const label = parentElement.querySelector(".record-label");
  const icon = parentElement.querySelector(".record-icon");
  const audio = parentElement.querySelector(".audio input");
  const status = parentElement.querySelector(".status");
  const supported = Boolean(navigator.mediaDevices?.getDisplayMedia && window.MediaRecorder);

  const update = () => {
    const recording = active !== null;
    recordButton.disabled = pending || !supported || (recording && active.state === "inactive");
    audio.disabled = pending || recording || !supported;
    label.textContent = recording ? "Stop recording" : "Record screen";
    icon.textContent = recording ? "■" : "●";
    status.textContent = supported ? message : "Screen recording requires a supported browser on localhost or HTTPS.";
    status.hidden = !status.textContent;
  };
  render = update;

  printButton.onclick = () => window.print();
  recordButton.onclick = () => {
    if (active) {
      stopRecording();
      update();
    } else if (!pending && supported) {
      void startRecording(audio.checked);
    }
  };
  update();

  return () => {
    printButton.onclick = null;
    recordButton.onclick = null;
    if (render === update) render = () => {};
  };
}
