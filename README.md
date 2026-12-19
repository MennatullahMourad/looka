<div align="center">

# LOOKA

**On-device AI for healthier screen use, Arabic storytelling and parental support for children aged 6–12**

**L**earning · **O**bservation · **O**cular awareness · **K**nowledge · **A**dventure

![Android](https://img.shields.io/badge/Android-7.0%2B-3DDC84?logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-native_service-7F52FF?logo=kotlin&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-3178C6?logo=react&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white)
![LiteRT](https://img.shields.io/badge/LiteRT-on--device-FF6F00?logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-blue)

</div>

LOOKA watches *how* a child uses a phone, not only *for how long*. A background service on the child's Android phone estimates viewing distance, counts blinks and detects long staring through the front camera, entirely on the device, and responds gently in any app. Around this core, LOOKA adds Egyptian Arabic audio stories with eye breaks, a study and sleep transition assistant, an adventure map, and a parent dashboard that also works on an iPhone.

> LOOKA gives approximate behavioural indicators. It is **not a medical device** and does not diagnose, prevent or treat any eye condition.

<p align="center"><img src="docs/images/screens.jpg" alt="Six LOOKA screens: child home, too-close alert over another app, two-minute eye break, audio story, study-time dimming and the parent web page" width="100%"></p>

## Highlights

| What | Result |
|---|---|
| **Blink detector v2** (our model) | 1.33 MB, 325,314 parameters, 2–2.6 ms per frame on a Galaxy A36 |
| Blink counting with 5 children on a real phone | event F1 **0.621**, equal to the agreement between two human observers (0.617) |
| Gain over the previous app method | **+44 %** event F1 on the held-out MPEblink test, **+27 %** with children |
| Distance from the iris, no depth sensor | mean error **2.63 cm** automatic, **1.48 cm** after optional calibration |
| Privacy | every frame processed in memory and discarded; nothing saved or uploaded |

## How it works

```mermaid
flowchart LR
    A[Front camera<br/>15 fps, foreground service] --> B[MediaPipe<br/>Face Landmarker]
    B --> C[Blink detector v2<br/>LiteRT]
    B --> D[Distance<br/>from iris size]
    B --> E[Quality guard<br/>dark / no face / head angle]
    C --> F[Decision engine<br/>personal baseline]
    D --> F
    E --> F
    F --> G[Hint → full-screen alert → 2-min eye break]
    F --> H[Study / sleep: dimming → PIN lock]
    F -. daily numbers only .-> I[(Firebase<br/>parent dashboard)]
```

- **Eye protection in any app.** Escalates from a small corner hint to a full-screen alert and, if the behaviour continues, a two-minute eye break. The quality guard keeps LOOKA silent when the picture cannot be trusted.
- **Transition assistant.** At the study or sleep time a parent sets, the screen dims gradually, locks behind the parent PIN and starts a two-minute eye break.
- **Stories.** Seven Egyptian Arabic stories (118 pages) narrated with Gemini 3.8 Flash TTS, with boy and girl versions, eye-break pages and a listen-only mode.
- **Parent dashboard.** On the child's phone behind a PIN, and on the web for parents with an iPhone.

## Blink detector v2

Blinks are rare (about 6 % of frames), so a model that always answers "open" scores 93.6 % accuracy. We therefore report **event F1** and **blink-rate error** (blinks per minute), split by person, with 95 % bootstrap intervals and a test set opened once.

```mermaid
flowchart LR
    T2[Teacher 2<br/>ResNet18 eye encoder + temporal layers] --> P[Pseudo-labels<br/>323,163 webcam frames]
    T3[Teacher 3<br/>BiGRU on 12 landmark features] --> P
    P --> S[Student v2<br/>eye CNN + causal temporal model]
    S --> X[Two LiteRT files<br/>1.33 MB total]
```

The student is causal (past frames plus a 2-frame look-ahead at 15 fps), trained exactly as it runs on the phone, and its on-device output matches Python to 3.7 × 10⁻⁸.

### Results

| Data | Blink detector v2 | k9 (previous model) | Blendshape (previous app rule) |
|---|---|---|---|
| Front-facing webcam video (Eyeblink8, cross-validated by clip): blinks found / detections that were real, of 100 | **97 / 98** | 98 / 87 | 88 / 96 |
| Front-facing webcam video: blink-rate error (blinks/min) | **0.43** | 1.30 | 1.25 |
| Held-out MPEblink test, phone-like frames (head ≤ 30°): event F1 / rate error | **0.719 / 4.88** | 0.658 / 7.62 | 0.515 / 10.62 |
| Held-out MPEblink test, all frames: event F1 | **0.649** | 0.582 | 0.450 |
| Final phone session (Galaxy A36, 5 children aged 6.5–11, 60 min): event F1 | **0.621** | 0.523 | 0.489 |

<p align="center"><img src="docs/images/session_blink.png" alt="Final phone session: event F1 and blink-rate error with 95 percent intervals for v2, k9 and the blendshape method, with the two observers' agreement of 0.617 marked" width="640"></p>

The student keeps 98 % of its teacher's test F1 with 35× fewer parameters.

## Distance from the iris

The horizontal iris diameter is about 11.7 mm in almost everyone, so distance follows from the iris size in pixels and the camera's focal length:

```
d = focal_px × 11.7 mm / iris_px
```

In a live ruler test at 20–50 cm with the same five children, the automatic mode had a mean absolute error of 2.63 cm, and 1.48 cm after a short optional calibration with the child's own iris. At the 30 cm too-close line the automatic error was 1.22 cm.

## Repository layout

```
app/                     React 19 + TypeScript + Vite UI, packaged with Capacitor
app/android/             Android app
  └─ app/src/main/java/com/looka/app/eye/   native Kotlin eye service, decision engine, alerts
  └─ app/src/main/assets/                   LiteRT models
ml/                      Python + PyTorch: blink models, distance, quality rules, evaluation, export
stories/                 story package format and narration tools
assets/                  stories, Looka and Lulu art, icons, voice lines
docs/                    interface contract, design system, datasets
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
