<p align="center"><img src="docs/images/looka_world.jpg" alt="The LOOKA world: Looka the owl with the child's phone at the centre, surrounded by eye protection, stories, the transition assistant, the adventure map and the parent dashboard" width="760"></p>

# LOOKA 🦉

**عيون صغيرة… ومغامرات كبيرة** — an on-device AI system for healthier screen use, Arabic storytelling and parental support for children aged 6–12.

**L**earning · **O**bservation · **O**cular awareness · **K**nowledge · **A**dventure

LOOKA is one integrated Android system:

- **Eye protection in any app.** A background service watches viewing distance, blinking and long staring through the front camera, entirely on the phone, and responds gently: a small hint from Looka the owl, then a full-screen rest, then a longer break if needed.
- **Our own blink detector.** *Blink detector v2* is a compact causal model (325,314 parameters, 1.33 MB, two LiteRT files) distilled from two larger teachers. It runs in real time on a mid-range phone.
- **Distance from the iris**, with no depth sensor; calibration is optional.
- **Egyptian Arabic audio stories** with built-in eye breaks and a listen-only mode.
- **A transition assistant** for study and sleep time: gradual dimming → PIN lock → two-minute eye break.
- **An adventure map** with stars for healthy habits.
- **A parent dashboard** behind a PIN, on the child's phone and on the web (works on an iPhone), linked through Firebase.

LOOKA gives approximate behavioural indicators. It is **not a medical device** and does not diagnose, prevent or treat any eye condition.

## Screens

<table>
<tr>
<td align="center"><img src="docs/images/screen_home.jpg" alt="Home" width="180"><br><sub>Home</sub></td>
<td align="center"><img src="docs/images/screen_stories.jpg" alt="Story library" width="180"><br><sub>Story library</sub></td>
<td align="center"><img src="docs/images/screen_story_page.jpg" alt="Story page" width="180"><br><sub>Story page</sub></td>
<td align="center"><img src="docs/images/screen_map.jpg" alt="Adventure map" width="180"><br><sub>Adventure map</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/images/screen_alert_too_close.jpg" alt="Too-close alert over any app" width="180"><br><sub>Too-close alert over any app</sub></td>
<td align="center"><img src="docs/images/screen_eye_break.jpg" alt="Two-minute eye break" width="180"><br><sub>Two-minute eye break</sub></td>
<td align="center"><img src="docs/images/screen_dimming.jpg" alt="Study time: gradual dimming" width="180"><br><sub>Study time: gradual dimming</sub></td>
<td align="center"><img src="docs/images/screen_parent_web.jpg" alt="Parent web (iPhone)" width="180"><br><sub>Parent web (iPhone)</sub></td>
</tr>
</table>

The app is in Egyptian Arabic. Screens are from a Samsung Galaxy A36; the child's name is a sample.

## Results

Blink detector v2 against the method the app used before it (MediaPipe blendshapes) and our previous phone model (k9):

| Data | Blink detector v2 | k9 | Blendshape |
|---|---|---|---|
| **Front-facing webcam video** (Eyeblink8, cross-validated by clip): blinks found / detections that were real, of 100 | **97 / 98** (F1 0.975) | 98 / 87 (F1 0.922) | 88 / 96 (F1 0.916) |
| Front-facing webcam video: counting error (blinks/min) | **0.43** | 1.30 | 1.25 |
| Development set (MPEblink val + Eyeblink8, out-of-fold): event F1 | **0.747** | 0.664 | 0.566 |
| Held-out MPEblink test, phone-like frames (head ≤ 30°): event F1 / counting error | **0.719 / 4.88** | 0.658 / 7.62 | 0.515 / 10.62 |
| Held-out MPEblink test, all frames (opened once): event F1 | **0.649** | 0.582 | 0.450 |
| **Final phone session** (Galaxy A36, 5 children aged 6.5–11, 60 min, same frames, vs human taps): event F1 | **0.621** | 0.523 | 0.489 |

<p align="center"><img src="docs/images/session_blink.png" alt="Final phone session with five children: event F1 0.621 for blink detector v2, 0.523 for k9 and 0.489 for the blendshape method, next to the 0.617 agreement between two human observers; with 95 percent intervals" width="720"></p>

The student keeps 98 % of its ResNet18 teacher's test F1 with 35× fewer parameters. In the final phone session v2 matched the agreement between two human observers (event F1 0.621 vs 0.617). Distance from the iris, without a depth sensor, reached a mean absolute error of 2.63 cm with no calibration and 1.48 cm after the optional calibration, in a live ruler test with the same five children.

## Repository layout

| Path | What |
|---|---|
| `app/` | React 19 + TypeScript + Vite UI, packaged with Capacitor 8 |
| `app/android/` | Android app; the native Kotlin eye service is in `app/src/main/java/com/looka/app/eye/` |
| `ml/` | Python + PyTorch: blink models, distance, quality rules, evaluation and export |
| `stories/` | Story package format and the narration tools |
| `assets/` | Stories, Looka and Lulu art, icons, voice lines |
| `docs/` | Interface contract (`CONTRACT.md`), design system (`DESIGN.md`), datasets (`DATASETS.md`) |
| `firestore.rules` | Security rules for parent linking and sync |

## Run the app

Requirements: Node.js 20+, Android Studio (with its bundled JDK), an Android phone with Android 7.0+.

```bash
cd app
npm install
npm run dev          # web UI at http://localhost:5173 (mock eye engine)
npm test             # unit tests
npm run build && npx cap sync android
npx cap run android  # build, install and open on a connected phone
```

Parent linking needs a Firebase project: copy the `VITE_FIREBASE_*` names from `.env.example` into `app/.env` and fill in the values from the Firebase console. Without them the app runs and the linking screens say it is not available. Never commit `.env`.

## Run the ML code

Python 3.11+ with `numpy`, `torch`, `opencv-python`, `mediapipe`, `Pillow`, `scipy` and `pytest` (export also needs `ai-edge-torch` and `ai-edge-litert`).

```bash
python -m pytest ml -q
```

Datasets are not included; see `ASSETS_AND_DATA.md` and `docs/DATASETS.md`.

## Privacy

All vision runs on the phone. Camera frames and eye crops are processed in memory and discarded; nothing is saved, logged or uploaded. Only daily summaries and schedules are synced to the parent account. This repository contains no recordings, frames or face images.

## Team

Faculty of Artificial Intelligence, Delta University for Science and Technology — AI317 Work-based Professional Project in Artificial Intelligence (I), Fall 2026/2027. Supervised by Dr. Reham Abd Elbaset Abd Elwahab Elsheikh.

- Mennatullah Mourad Awad Ali Elshoura
- Shimaa Mansour Elshahat Abd Elghafar Abo Elfatouh
- Menna Abo Elkheir Abd Elaziz Mohamed Abo Elkheir

## Licence

Code: MIT (`LICENSE`). Models, stories, pictures, narration and datasets have their own terms: `ASSETS_AND_DATA.md`.
