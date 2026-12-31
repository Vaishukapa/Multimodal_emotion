# Multimodal Emotion and Behaviour Intelligence

**MoodLens** is a local prototype for deep learning and computer vision. Use **Sample Scenarios** to try the built-in examples, or **Live Analysis** to process your own camera and microphone. Live results update in four-second windows, with the actual processing time shown in the dashboard.

## Run in Antigravity on Windows

1. Extract the ZIP. In Antigravity, open the extracted **multimodal-emotion-intelligence** folder containing `app.py`.
2. Open its terminal and run these PowerShell commands. Use Python 3.12. The commands call the virtual environment’s Python directly.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
   ```

3. Open **http://localhost:8501** in Chrome or Edge. Sign in with your existing MoodLens account or choose **New user? Create an account**. Then use the sidebar to navigate.
4. Select **Live Analysis**, choose your devices and **Spoken language**, and click **START**. Allow browser access. Face the camera and speak a short sentence in the language you selected.

## Local accounts

MoodLens keeps accounts on this computer. The first run after updating imports your previous login from `.moodlens-login.json`. Keep that file in the existing project folder during the update. New and migrated accounts are stored in `.moodlens-accounts.sqlite3`. Both files are excluded from Git.

- **Create an account** on the sign-in page. Save the one-time recovery code privately before continuing.
- **Account** in the sidebar lets you sign out, change your password, or generate a recovery code using your current password. If you already had a MoodLens login, generate a code here.
- **Forgot password?** uses your username and the most recent recovery code. A successful reset replaces the old code with a new one to save.
- If you lose your recovery code, use the Antigravity terminal on the computer where MoodLens runs. Run `.\.venv\Scripts\python.exe local_login.py --reset`, then enter your username and choose a new password. This is the local account recovery method for the project owner.

## Live analysis

The camera and capture status are on the left and results are on the right. On a narrow screen, the results appear below the camera. **Last updated** shows how long ago the displayed result arrived. In **Group** mode, match each person's result card to the numbered box of the same color in the analyzed frame below the live camera. The session summary appears in the results panel after **STOP**.

The first full English live run may download roughly 1.3 GB of model weights. To download and check the English checkpoints before opening the app, run `.\.venv\Scripts\python.exe models.py`. Hugging Face stores the weights in its local cache. The CPU setup above also works on systems without an NVIDIA GPU. The sample scenarios require only the installed app dependencies and use illustrative scores.

**Spoken language** supports English, Telugu, Tamil, Kannada, and Hindi. The four Indian languages share Whisper Small with the Vaakku Indic adapter and one BERT sentiment checkpoint. Their first use downloads about 2.1 GB of additional weights. Whisper produces a transcript in the selected language and BERT scores that text directly. The vocal-emotion classifier was developed for English audio, so vocal-emotion estimates in other languages are experimental. In Group mode, select the language spoken into the room's shared microphone. During multilingual processing, the Results panel shows the elapsed time. Facial results can appear before the transcript and speech results. With **Microphone only**, speak a short, clear sentence and wait for the first result before pressing **STOP**. A window can contain face results even if you stop before the speech model finishes.

## Print and record a demo

Use **Print** at the top of the dashboard to open the browser’s print dialog. Select **Record screen** and choose the tab, window, or screen to capture. Tick **Include microphone** before recording if you want narration. Choose **Stop recording** to save the video through your browser downloads. The **STOP** button in Live Analysis ends AI capture and shows the summary while the screen recording continues. Screen recording runs in the browser and requires localhost or HTTPS.

## Photo analysis

Open **Photo Analysis** and choose **Upload a photo** to browse for a JPG or PNG, or choose **Take a photo** to use your webcam. The analyzed photo stays above its **Photo summary**. When several faces are detected, match the numbered boxes in the image to the expression cards below it. Use **Retake photo** to take a new picture. The camera widget can briefly show a permission notice while it connects. MoodLens keeps the capture instructions and **Camera preview missing?** help visible until you take the photo.

Photo Analysis uses the face model and keeps the image in the app session while you are on that page. Images can be up to 24 megapixels. The webcam photo works through localhost or HTTPS. The summary describes visible facial expressions.

## Data flow

| Signal | Processing | What the dashboard shows |
| --- | --- | --- |
| Camera | WebRTC → OpenCV frontal face detection → ViT expression classification | Face presence and the strongest expression label |
| Microphone | WebRTC → PyAV mono 16 kHz resampling → speech and transcription check → Wav2Vec2 | Speech activity and the strongest vocal emotion label |
| Spoken words | Same audio window → selected Whisper checkpoint → BERT sentiment classifier for that language | Original-language transcript and positive/negative text sentiment |
| All usable signals | Map classifier probabilities to shared valence features → weighted fusion | Positive, neutral, negative, uncertain, or insufficient signal |

The audio/video callbacks keep a bounded buffer in memory. The inference worker takes the latest audio window and a nearby camera frame. If processing is slower than capture, the app uses the newest available window when the worker frees up. The live camera preview is continuous. The dashboard updates after each inference window completes.

Click **STOP** to release the devices and see the **Session summary**. Its bars show how often each label was the top model prediction among completed windows where that signal was available. A label that never placed first has a 0% bar. **Mixed** means two or more labels tied for most frequent. Select **Download summary as CSV** to open the results in Excel. A new capture starts a new summary.

Live Analysis explains when a face, microphone input, or speech is missing. Silence and brief noises are filtered before transcription. Clear peaks above a quiet background get a second speech check at a higher level. MoodLens then asks Whisper to confirm that the remaining sound contains usable words before running speech emotion and text sentiment. Empty transcripts contribute no voice or text counts to the summary. Very soft or unclear speech may also be skipped if Whisper cannot confirm the words.

The face model supports **Angry, Disgusted, Fearful, Happy, Neutral, Sad, and Surprised**. Expand **All facial expression scores** to see the full distribution. The dashboard flags when the top two face scores are less than 10 percentage points apart. For a clearer view, face the camera in even lighting and keep one face in frame.

### Group analysis

In **Live Analysis**, choose **Group** and set **People in this session** before clicking **START**. For example, choose **2** for two participants. The app draws numbered boxes on the analyzed frame and reuses those two labels when a face is briefly missed. It matches each face to the closest recently observed position and uses the selected count to limit the labels. Keep the same participants in roughly the same seats, since crossing paths or switching seats can swap labels.

Vocal emotion and text sentiment appear once for the room’s shared microphone. The app has no audio-to-face assignment in Group mode. After **STOP**, expand each person’s summary or use **Download summary as CSV**. The group CSV includes a **Scope** column for each person and the room.

## Fusion and uncertainty

For each modality, map the available model scores into **positive**, **neutral**, and **negative**. For example, a happy expression or voice maps to positive, while angry and sad map to negative. Face surprise is left unmapped because its valence is ambiguous. The text model is binary, so it contributes zero neutral probability.

The base weights are 0.4 face, 0.4 voice, and 0.2 text. Each weight is multiplied by the model’s mapped probability mass, and the remaining weights are normalized over usable signals. A modality is excluded when the mapped mass is below 0.25. Speech and text share an input, so they can share errors.

Uncertainty combines normalized entropy (55%), weighted disagreement between each modality and the fused distribution (30%), and missing or unmapped signal coverage (15%). The app displays **Uncertain** when the heuristic score reaches 55% or the difference between the two highest fused scores is below 15 percentage points. With no usable input it displays **Insufficient signal**. These thresholds and weights are prototype defaults. The percentage has no statistical calibration.

When the outcome is **Uncertain**, the dashboard shows which rule triggered it. It displays the top two scores if they are close and describes the largest contributor if the uncertainty cutoff was reached.

## Demonstration and evaluation

| Check | What to try | Expected result |
| --- | --- | --- |
| Agreement | Pick **Face, voice, and words agree** in Sample Scenarios | Positive combined result with all three signals |
| Disagreement | Pick **Face and voice tell different stories** | Uncertain result with an explanation |
| Missing inputs | Pick **No input available** | Insufficient signal |
| Camera only | Look at the camera, then leave the frame | Face activity and expression update. No speech or text score appears |
| Microphone only | Select a language, speak a short sentence, then pause | Speech activity and original-language text appear. Voice and text scores clear once the next silent window is processed |
| Stop capture | Click **STOP** after several live results | Capture ends and the session summary shows the facial expression, speech emotion, and text sentiment counts |
| Performance | Run the same short demo several times | Record median and slowest processing times and note your hardware |

For a formal evaluation, collect consented, labelled clips with variation in lighting, background noise, and accents. Compare single-model and fused macro-F1 on held-out speakers. Report accuracy and coverage together when the system can abstain. Model predictions are estimates of expression, vocal tone, and text sentiment. Face and speech activity are simple observed cues. The app processes media locally in memory and does not record sessions. Demonstrate with your own inputs or consenting participants.

## Checkpoints and dependencies

- [Facial expression ViT](https://huggingface.co/trpakov/vit-face-expression)
- [Wav2Vec2 SUPERB speech emotion](https://huggingface.co/superb/wav2vec2-base-superb-er)
- [Whisper Tiny English](https://huggingface.co/openai/whisper-tiny.en)
- [Whisper Small multilingual](https://huggingface.co/openai/whisper-small)
- [Vaakku Indic Whisper adapter](https://huggingface.co/rudra11/vaakku-whisper-small)
- [BERT Base SST-2 SafeTensors checkpoint](https://huggingface.co/textattack/bert-base-uncased-SST-2/tree/205ffbd1bc5c5b89802266f4948a601f53556b00)
- [Indic multilingual BERT sentiment](https://huggingface.co/kumar2708rohit/indic-sentiment-model)
- [Streamlit WebRTC](https://github.com/whitphx/streamlit-webrtc)
