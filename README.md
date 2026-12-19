<div align="center">

<img src="docs/images/looka_logo.png" alt="LOOKA logo with Looka the owl" width="440">

# LOOKA

### On-device AI for healthier screen use, Arabic storytelling and parental support for children aged 6–12

**L**earning · **O**bservation · **O**cular awareness · **K**nowledge · **A**dventure

![Android](https://img.shields.io/badge/Android-7.0%2B-3DDC84?logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-native_service-7F52FF?logo=kotlin&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-3178C6?logo=react&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white)
![LiteRT](https://img.shields.io/badge/LiteRT-on--device-FF6F00?logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face_Landmarker-0097A7?logo=google&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-blue)

![Blink event F1](https://img.shields.io/badge/blink_F1_with_children-0.621_(humans_0.617)-1FA39A)
![Held-out test](https://img.shields.io/badge/held--out_test-%2B44%25_F1-1FA39A)
![Webcam blinks](https://img.shields.io/badge/webcam-97%2F100_blinks_found-1FA39A)
![Distance error](https://img.shields.io/badge/distance_error-2.63_cm_(1.48_calibrated)-2F7BD8)
![Model size](https://img.shields.io/badge/model-1.33_MB-8B6BE0)
![Latency](https://img.shields.io/badge/latency-2.6_ms%2Fframe-8B6BE0)

<img src="docs/images/screens.jpg" alt="Six LOOKA screens: child home, too-close alert over another app, two-minute eye break, audio story, study-time dimming and the parent web page" width="100%">

[The app](#the-app) · [How it works](#how-it-works) · [Blink detector v2](#blink-detector-v2) · [Distance](#distance-from-the-iris) · [Stories](#stories) · [Getting started](#getting-started) · [Team](#team)

</div>

---

LOOKA watches *how* a child uses a phone, not only *for how long*. A background service on the child's Android phone estimates viewing distance, counts blinks and detects long staring through the front camera, entirely on the device, and responds gently in any app. Around this core, LOOKA adds Egyptian Arabic audio stories with eye breaks, a study and sleep transition assistant, an adventure map, and a parent dashboard that also works on an iPhone.

> [!NOTE]
> LOOKA gives approximate behavioural indicators. It is **not a medical device** and does not diagnose, prevent or treat any eye condition.

## Highlights

| What | Result |
|---|---|
| **Blink detector v2** (our model) | 1.33 MB, 325,314 parameters, 2–2.6 ms per frame on a Galaxy A36 |
| Blink counting with 5 children on a real phone | event F1 **0.621**, equal to the agreement between two human observers (0.617) |
| Gain over the previous app method | **+44 %** event F1 on the held-out MPEblink test, **+27 %** with children |
| Distance from the iris, no depth sensor | mean error **2.63 cm** automatic, **1.48 cm** after optional calibration |
| Privacy | every frame processed in memory and discarded; nothing saved or uploaded |

## The app

The child's app is in Egyptian Arabic. All screens below are from a Samsung Galaxy A36; the child's name is a sample.

### Eye protection in any app

A gentle ladder: Looka gives a small hint first, then a full-screen reminder over whatever app is open, and a two-minute eye break only if the behaviour continues. A quality guard keeps LOOKA silent when the picture is too dark, no face is visible or the head is turned.

<img src="docs/images/app_eye_protection.jpg" alt="Corner hint, full-screen too-close alert and the two-minute eye break" width="100%">

### Arabic audio stories

Seven stories (118 pages) narrated in a warm Egyptian voice, with boy and girl versions, picture questions, eye-break pages and a listen-only mode.

<img src="docs/images/app_stories.jpg" alt="Story library, a narrated story page and a picture question" width="100%">

### Home and adventure map

Healthy breaks earn stars that move the child across a floating-islands kingdom.

<img src="docs/images/app_adventure.jpg" alt="Child home screen, adventure map and kingdoms" width="100%">

### Transition assistant

At the study or sleep time a parent sets, the screen dims gradually, locks behind the parent PIN and starts a two-minute eye break.

<img src="docs/images/app_transition.jpg" alt="Gradual dimming, parent PIN lock and the two-minute eye break" width="100%">

### Parent dashboard

Daily summaries, weekly reports, schedules and settings, on the child's phone behind a PIN and on the web for parents with an iPhone.

<img src="docs/images/app_parents.jpg" alt="Parent home on the child's phone, reports and the parent web page" width="100%">

### Setup, privacy and calibration

A short first-launch flow explains in plain Arabic what the camera does and does not do. Distance calibration is optional.

<img src="docs/images/app_setup.jpg" alt="Welcome screen, privacy promise and the optional distance calibration" width="100%">

## How it works

<img src="docs/images/pipeline.png" alt="On-device eye-protection pipeline: front camera, MediaPipe Face Landmarker, blink detector v2, distance from iris and quality guard, decision engine, overlay alerts and a numbers-only log" width="100%">

The child experience is a React web UI inside Capacitor; eye protection is a native Kotlin foreground service, so it keeps working while the child uses other apps.

<img src="docs/images/architecture.png" alt="Hybrid app architecture: web UI in a Capacitor WebView, a Capacitor plugin with a written interface contract, the native Kotlin eye service, Android overlay alerts and Firebase for parent linking" width="100%">

## Blink detector v2

Blinks are rare (about 6 % of frames), so a model that always answers "open" scores 93.6 % accuracy. We therefore report **event F1** and **blink-rate error** (blinks per minute), split by person, with 95 % bootstrap intervals and a test set opened once.

**Training.** Two larger teachers labelled 323,163 frames of real webcam video; a small causal student learned from those labels and was exported to LiteRT, with a Python ↔ Kotlin parity check (max difference 3.7 × 10⁻⁸).

<img src="docs/images/blink_training.png" alt="How blink detector v2 was trained: two teachers, calibration, soft labels on RLDD webcam video, the student, an out-of-fold counting rule, LiteRT export, parity check and the phone" width="100%">

**Model.** An eye CNN per frame and a causal temporal model over the last 32 frames, followed by a peak-counting rule.

<img src="docs/images/blink_model.png" alt="Blink detector v2 architecture: eye crops and 12 face features into an eye CNN and a causal temporal model, then blink probability, peak counting and blinks per minute" width="100%">

### Results

| Data | Blink detector v2 | k9 (previous model) | Blendshape (previous app rule) |
|---|---|---|---|
| Front-facing webcam video (Eyeblink8, cross-validated by clip): blinks found / detections that were real, of 100 | **97 / 98** | 98 / 87 | 88 / 96 |
| Front-facing webcam video: blink-rate error (blinks/min) | **0.43** | 1.30 | 1.25 |
| Held-out MPEblink test, phone-like frames (head ≤ 30°): event F1 / rate error | **0.719 / 4.88** | 0.658 / 7.62 | 0.515 / 10.62 |
| Held-out MPEblink test, all frames: event F1 | **0.649** | 0.582 | 0.450 |
| Final phone session (Galaxy A36, 5 children aged 6.5–11, 60 min): event F1 | **0.621** | 0.523 | 0.489 |

<table>
<tr>
<td width="50%"><img src="docs/images/result_webcam.png" alt="Front-facing webcam video: event F1 and blink-rate error for v2, teacher 2, k9 and the blendshape method"><br><sub><b>Front-facing webcam video</b> (Eyeblink8, 404 blinks)</sub></td>
<td width="50%"><img src="docs/images/result_test.png" alt="Held-out MPEblink test: event F1 and blink-rate error for v2, both teachers, k9 and the blendshape method"><br><sub><b>Held-out MPEblink test</b> (135 videos, 1,376 blinks, opened once)</sub></td>
</tr>
</table>

<p align="center"><img src="docs/images/result_children.png" alt="Final phone session with five children: event F1 and blink-rate error with 95 percent intervals, and the 0.617 agreement between two human observers" width="720"><br><sub><b>Final phone session</b>: Galaxy A36, 5 children aged 6.5–11, compared with two human observers</sub></p>

The student keeps 98 % of its teacher's test F1 with 35× fewer parameters.

## Distance from the iris

The horizontal iris diameter is about 11.7 mm in almost everyone, so distance follows from the iris size in pixels and the camera's focal length. No depth sensor is needed, and calibration is optional.

<img src="docs/images/distance.png" alt="Distance from the iris: iris width in pixels and the camera focal length give d = f_px × 11.7 mm / iris_px, with an optional parent calibration" width="100%">

<p align="center"><img src="docs/images/result_distance.png" alt="Live ruler test with five children: mean absolute error per distance, automatic and after calibration" width="720"><br><sub><b>Live ruler test</b>: 2.63 cm automatic, 1.48 cm after calibration; 1.22 cm at the 30 cm too-close line</sub></p>

## Stories

Openly licensed stories are adapted to Egyptian Arabic, narrated with Gemini 3.8 Flash TTS through a pronunciation table of 144 entries, and packaged with their credits and licences.

<img src="docs/images/story_pipeline.png" alt="Story pipeline from source story to adapted text, narration, packaging and the in-app reader" width="100%">

## Repository layout

```
app/                     React 19 + TypeScript + Vite UI, packaged with Capacitor
app/android/             Android app
  └─ app/src/main/java/com/looka/app/eye/   native Kotlin eye service, decision engine, alerts
  └─ app/src/main/assets/                   LiteRT models
ml/                      Python + PyTorch: blink models, distance, quality rules, evaluation, export
stories/                 story package format and narration tools
assets/                  stories, Looka and Lulu art, icons, voice lines
docs/                    interface contract, design system, datasets, README images
firestore.rules          security rules for parent linking and sync
```

## Getting started

### App

Requirements: Node.js 20+, Android Studio (bundled JDK), an Android phone with Android 7.0+.

```bash
cd app
npm install
npm run dev          # web UI at http://localhost:5173 with a mock eye engine
npm test             # unit tests
npm run build && npx cap sync android
npx cap run android  # build, install and open on a connected phone
```

Parent linking needs a Firebase project: copy the `VITE_FIREBASE_*` names from `.env.example` into `app/.env` and fill in your own values. Without them the app runs and the linking screens say linking is unavailable. Never commit `.env`.

### ML

Python 3.11+ with `numpy`, `torch`, `opencv-python`, `mediapipe`, `Pillow`, `scipy` and `pytest` (export also needs `ai-edge-torch` and `ai-edge-litert`).

```bash
python -m pytest ml -q
```

Datasets are not included; see [`ASSETS_AND_DATA.md`](ASSETS_AND_DATA.md) and [`docs/DATASETS.md`](docs/DATASETS.md).

## Privacy and ethics

- All vision runs on the phone. Frames and eye crops are processed in memory and discarded; nothing is saved, logged or uploaded.
- A permanent notification tells the family that the camera works on the phone only.
- Only daily summaries and schedules sync to the parent account.
- Children took part in the phone sessions only with their parents' consent, and only numbers were recorded.
- This repository contains no recordings, frames or face images.

## Limitations

- v2 is precise but still misses some blinks in hard, in-the-wild video.
- The phone sessions covered five children on one phone model, so intervals are wide.
- MPEblink and RT-BENE allow non-commercial research only; a commercial release needs retraining on cleared data.
- The quality rules worked in their dedicated tests, but their false-alarm rate in daily use is not yet measured.

## Team

Faculty of Artificial Intelligence, Delta University for Science and Technology — AI317 Work-based Professional Project in Artificial Intelligence (I), Fall 2026/2027.
Supervised by **Dr. Reham Abd Elbaset Abd Elwahab Elsheikh**.

- Mennatullah Mourad Awad Ali Elshoura
- Shimaa Mansour Elshahat Abd Elghafar Abo Elfatouh
- Menna Abo Elkheir Abd Elaziz Mohamed Abo Elkheir

## License

Code is released under the [MIT License](LICENSE). Models, stories, illustrations, narration and datasets have their own terms, listed in [`ASSETS_AND_DATA.md`](ASSETS_AND_DATA.md).
