# Assets, models and data: what you may reuse

The source code is under the MIT licence (`LICENSE`). Everything below has its own terms.

## Models in this repository

| File | What | Terms |
|---|---|---|
| `app/android/app/src/main/assets/blink_v2_eye.tflite`, `blink_v2_temporal.tflite` | Blink detector v2 (the shipped model) | Trained on MPEblink and RT-BENE, which allow **non-commercial research use only**. Use these model files for non-commercial research and education only. A commercial product needs retraining on data cleared for commercial use. |
| `blink_k5.tflite`, `blink_k9.tflite` | Earlier blink models, kept as baselines | Same as above |

MediaPipe Face Landmarker is downloaded and used under Google's terms (Apache 2.0 for the MediaPipe framework).

## Datasets (not included)

No dataset file, video, frame or face image is in this repository. To retrain, download each dataset from its official source and follow its licence:

| Dataset | Used for | Licence / terms |
|---|---|---|
| MPEblink (Zenodo 7754768) | Training, validation, final held-out test | Non-commercial research use only |
| RT-BENE (Zenodo 3685316) | Teacher training | CC BY-NC-SA 4.0 |
| UTA-RLDD | Unlabelled video for soft labels | No licence stated: academic use only |
| Eyeblink8 | Development check of the counting rule | GPL-3.0 |
| FairFace | Face-tracking check on children's photos | See the dataset card |
| MRL Eye | Reflection check | See the dataset page |

More detail: `docs/DATASETS.md`.

## Stories, pictures and narration

| Asset | Source | Terms |
|---|---|---|
| Six adapted stories (`assets/stories/dadd-*`): text and illustrations | «حكايات ض 2», DADD-Initiative e.V., 2023; adapted to Egyptian Arabic by the LOOKA team | CC BY-SA 4.0 (share-alike: adaptations keep the same licence). Credits in each `story.json` and `CREDITS.md`. |
| Looka's story (`assets/stories/looka-origin`), Looka, Lulu, the app icon and the art in `assets/` | LOOKA team | © the LOOKA team. Free to view; ask the team before reusing the characters. |
| Story narration and spoken alerts (`*.mp3`) | Voiced with Gemini 3.8 Flash TTS through the Gemini API (free tier) | Google's API terms apply; check them before any commercial use. |

## Privacy

LOOKA processes camera frames on the phone and discards them. The app never saves, uploads or logs frames or face images, and this repository contains none. Our phone sessions recorded numbers only, with parents' consent for children.
