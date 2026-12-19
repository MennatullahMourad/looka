# DATASETS

Links checked 2026-10-19 unless marked "verify". Read each licence page before downloading. Never commit data (`ml/data/` is gitignored). Do not redistribute research-only datasets or their links outside the team/supervisor.

| Dataset | Use | Licence / access | Link | Status |
|---|---|---|---|---|
| RT-BENE | Blink model **training** (17 subjects in the record, 16 used by the official split — s006 discarded; eye patches open/blink; drop 0.5; official subject folds) | CC BY-NC-SA 4.0, direct download (936,997,230 bytes, 35 files) | https://zenodo.org/records/3685316 | downloaded 2026-10-21 — see stats below |
| MPEblink (CVPR 2023) | Blink **external test** (replaces HUST-LEBW): 686 untrimmed in-the-wild videos (zip checked: train 423 / val 128 / test 135) from 86 movies, 1–8 people per video, 8,748 blink events (paper figures, not re-counted); per-person face boxes, tracks, 68 landmarks, blink start/end frames. Use the official test split only | CC BY-NC-SA 4.0, non-commercial research only, open on Zenodo; one zip 21,636,349,225 bytes, MD5 `c4a596ba4ebc249c069137aef9eb8811` | https://zenodo.org/records/7754768 | not downloaded — prepared on **Google Colab** (not enough laptop disk) with `ml/notebooks/prepare_mpeblink_colab.ipynb` (**full run done 2026-11-03**, results in "MPEblink (Colab…)" below): download → MediaPipe eye crops + per-frame labels → save only processed files to Drive `My Drive/looka/mpeblink_processed/` (private). See below |
| Eyeblink8 | Blink **development evaluation only** (model / counting-rule choice; never trained on): 8 home-webcam videos, 4 people (1 with glasses), 408 labelled blinks, 70,992 annotated frames, 640×480 (source page) | GPL-3.0 — source page: "All data available here is under GPL3 license" (checked 2026-12-18). Cite: T. Drutarovsky, A. Fogelton, "Eye Blink Detection Using Variance of Motion Vectors", ECCV 2014 Workshops, LNCS 8927, pp. 436–448, doi:10.1007/978-3-319-16199-0_31 | https://www.blinkingmatters.com/research (zip: https://www.blinkingmatters.com/files/upload/research/eyeblink8.zip) | used 2026-12-13 on Colab only [eyeblink8-001]; videos not on laptops, not in git |
| HUST-LEBW | (was the blink external test) | Research only, no redistribution | https://thorhu.github.io/Eyeblink-in-the-wild/ | **blocked (2026-10-21)**: MEGA folder empty; Baidu needs a Chinese phone number. Authors emailed for a new link; replaced by MPEblink |
| MRL Eye | Quality model **training** (84,898 IR eye images, 37 subjects; glasses/reflection/lighting labels in the file name) | Original licence not stated → academic use only. Kaggle mirror: "MIT" stated by the uploader (forked version; not the original authors' licence) | original https://mrl.cs.vsb.cz/eyedataset.html (not reachable 2026-10-23); **used: Kaggle mirror** https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset | downloaded 2026-10-23 from the mirror — 84,898 images, 37 subjects. **Mirror's train/val/test split leaks subjects → re-split by subject.** See below |
| CEW | Eye-state **external test** (2,423 images (1,231 open + 1,192 closed); closed from the Internet, open from LFW) | Research only, no commercial use, no redistribution (no named licence; © 2014 Xiaoyang Tan) | https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html | downloaded 2026-10-23 (all 3 archives): **open 1,231 / closed 1,192** in the 100×100 faces and 24×24 eye patches (per eye); high-res raw faces = closed only. See below |
| CMDP | Distance formula comparison (53 people × 7 distances) | CC-BY | https://data.caltech.edu/records/20110 | not downloaded |
| Face2Cam | Distance formula comparison (3,240 images, 36 adults, 30–80 cm) | Dataset licence: verify (paper CC BY-NC-ND 4.0) | https://scholarship.richmond.edu/psychology-faculty-publications/128 | not downloaded |
| Children blink 45 (Chidi-Egboka et al., UNSW) | **Reference values only** (not training): blink rate + mean interblink interval of 45 children 6–15 measured with a spectacle-mounted eye tracker during digital device use, one row per child | CC BY 4.0 (attribution) | https://data.mendeley.com/datasets/vyb5fv6ppp/1 (DOI 10.17632/vyb5fv6ppp.1) | downloaded 2026-10-23 — see "Children data" |
| Cilia/Carette eye-tracking (ASD research) | **Reference values only** (not training): blink events per minute and blink durations of typically-developing (TD) children from SMI eye-tracker samples; ASD children are not used | CC BY 4.0 (attribution) | https://doi.org/10.6084/m9.figshare.20113592.v1 | downloaded 2026-10-23 — see "Children data" |
| UTA-RLDD | **Unlabelled video for Blink v2 teacher soft labels (2026-12-04)**; no blink labels. See "Blink v2" below | Licence not stated (cite arXiv 1904.07312); 111.3 GB on Menna's Drive, processed only on Colab | https://sites.google.com/view/utarldd/home | Fold1_part1 first (Colab) |
| FFHQ Glasses Detection (labels only) | **Not used: the classifier was dropped 2026-11-02 and the files were deleted from Menna's laptop 2026-11-03.** It was a candidate for an optional glasses classifier: 16,923 labelme JSON files (rectangle label `Glasses`, images 1024×1024), one per FFHQ image that has glasses. Paper: 70,000 images, "over 16,000" with eyewear, boxes made semi-automatically (3 zero-shot detectors + manual review), so labels are not perfect | Labels: CC BY-NC-ND 4.0 (Zenodo record, read by Menna 2026-11-02) → non-commercial, no redistribution of the data or of modified versions; FFHQ images (from the FFHQ README, read 2026-11-02): Flickr photos under CC BY 2.0 / CC BY-NC 2.0 / Public Domain Mark / CC0 / US Government works (per-image licence + author in `ffhq-dataset-v2.json`), FFHQ JSON + script CC BY-NC-SA 4.0, and NVIDIA says it must not be used for face-recognition development; sizes: 1024×1024 PNG 89.1 GB, **128×128 thumbnails 1.95 GB**, metadata JSON 255 MB; NVIDIA split = first 60,000 train / last 10,000 validation | https://doi.org/10.5281/zenodo.14252074 (paper: Sensors 2024, 24(23), 7697) | labels downloaded 2026-11-02; **images not downloaded**; the labels hold no age; the paper does not mention children (ages would come from FFHQ-Aging, not checked) |

Background references (not training data):
- One-hour smartphone gaming in school-aged children (UNSW; data on request): https://data.mendeley.com/datasets/zn64p6r992
- aplore3::myopia (618 children, R package, GPL): https://rdrr.io/cran/aplore3/man/myopia.html

Excluded and why: mEBAL/mEBAL2 (signed agreement), GazeCapture (registration), SynBlink (Baidu only), TabletGaze & GazeBase (old link / eye-tracker data), ChildPlay & ChildGaze (no blink labels, YouTube rights), MMDB (toddlers), ChildLens (chest camera), DROZY / FatigueView / NTHU-DDD (driver drowsiness ≠ screen eye strain).

Stated limitation: no verified public dataset for training blink detection on children's videos was found; models are trained on adults and performance on children is future work.

## Considered 2026-11-02 (read from the source pages; none added to the table above)
Question asked: is there glasses data with children, and do the child datasets in a pasted list fit LOOKA (front camera, blink)? **Result: no dataset with children + glasses labels was found; none of the child datasets has blink labels on front-camera video.** Items marked "not found" were not on the page we read — they are not claimed either way.

| Dataset | What the page says | Verdict |
|---|---|---|
| SoF | 112 people, 2,662 originals (42,592 with synthetic occlusion/filters); metadata has `glassesType` and age (age range not on the page); "FREE for reasonable academic fair use"; Google Drive 1.69 GB | few people, no child information → not used |
| MeGlass | 47,917 images, 1,710 identities, from MegaFace; labels only black eyeglasses = 1 / none = 0; 120×120 crops 335.8 MB (Drive / Baidu); repo says MIT but no licence text, stated use "face recognition"; ages not stated | black frames only, licence unclear → not used |
| glasses-detector (mantasu, GitHub) | a list of 32 glasses datasets (Kaggle / Roboflow / Drive); no counts, licences or children on the page | check each one before any use |
| UFPR-Eyeglasses, SPECFACE, Roboflow | reviewed earlier on 2026-11-02 from the papers: no children; UFPR "under author request"; SPECFACE 60 people aged 20–60; Roboflow = many separate user sets | not used |
| ChildPlay Gaze (Zenodo 8252535) | CC BY-NC 4.0, open; the only file is a **5.9 MB** `.tar.gz` (annotations, no frames); 401 clips from 95 YouTube videos, 120,549 frames; per person: head box, 2D gaze point, gaze class (7 classes, one is closed eyes), adult/child label; task = gaze following in third-person video; about 10 % of the videos are CC BY, the rest default YouTube licence (paper) | stays excluded (no blink labels, YouTube rights, different task) |
| EED-Astig (Sci Data 2026, Zenodo 10.5281/zenodo.18976824) | **restricted access** under a Data Use Agreement; abstract 640 children aged 3–6 but the Methods say 600 (inconsistent in the paper); 5 JPEG periocular views per child (iPhone 12, 33 cm); corneal masks + eyelid/canthus keypoints; astigmatism severity grades | medical purpose, restricted → not used. "1,114 images" from the pasted list: not found |
| CAFE | 154 children aged 2–8 (range 2.7–8.7 y), 1,192 posed photos in a lab; access through Databrary — faculty must register and grant students access | posed expressions, no eye-state labels → not used |
| LIRIS-CSE | 12 children aged 6–12 (mean 7.3 y), spontaneous expressions; clip count, resolution and access terms: not found | small → not used |
| mEBAL2 | 180 students, 21,100 sequences (blink / no blink), RGB + 2 NIR; access terms not re-checked today (earlier record: signed agreement); "mean age 22.23" from the pasted list: not found | adults → stays excluded |
| PopEYE (Zenodo 10.5281/zenodo.18430187) | CC BY 4.0; 14,976 NIR PNG 772×520, 22 subjects, 3.0 GB; 6 classes: closed 1,790, correct 8,160, gaze up/down/left/right; custom ophthalmic close-up setup; ages not stated | not a phone RGB front camera → not used |
| FairFace (HF card HuggingFaceM4/FairFace) | metadata `license: cc-by-4.0` but the card's "Licensing Information" says "[More Information Needed]"; 9 age bins: 0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, 70+; splits train 86,744 + validation 10,954 = 97,698 (card total 108,501, difference not explained); images from YFCC-100M Flickr (per-image Flickr licences not checked) | needed for the child-domain audit (task in PROJECT.md). **Official licence checked 2026-11-21 (Shaimaa): the README at github.com/joojs/fairface says "License: CC BY 4.0"**; the paper says the YFCC-100M Flickr images "can be freely shared for a research purpose". Use: audit only (MediaPipe numbers per age group); images read in memory on Colab, never saved, shown or redistributed; cite Kärkkäinen & Joo, WACV 2021 |

Not a dataset problem, but a design consequence: with no child video + blink ground truth, any "adult-trained vs child fine-tuned" comparison cannot be run. The research core in PROJECT.md (2026-10-23) already avoids that: simulation + secondary-data analysis, not a validation on children. Recording children is excluded in `IDEA.md` ("No recording of children; no own data collection except the ruler test on ourselves").

## Blink v2 (2026-12-04): external teachers, leakage, new data
Rule: an external model never gives soft labels on data it was trained on, or on any of our test splits (MPEblink test, RT-BENE fold 3). If its training data is unconfirmed for a dataset, we say so and do not use it there.

### BlinkLinMulT (Fodor et al.), external teachers + published baselines
- **Licence: MIT** for code and weights (GitHub repo + Hugging Face `fodorad/blink_detection`). The training corpora keep their own licences. Install `pip install "blinklinmult[onnx]"`. Input: 64x64 RGB square eye crops, values in [0, 1].
Sources (all read 2026-12-04):
- **[P]** Paper: Fodor, Á.; Fenech, K.; Lőrincz, A. "BlinkLinMulT: Transformer-Based Eye Blink Detection". *J. Imaging* 2023, 9, 196, https://doi.org/10.3390/jimaging9100196 (PDF from adamfodor.com).
- **[R]** GitHub README: https://github.com/fodorad/BlinkLinMulT (`README.md`, main branch).
- **[D]** https://github.com/fodorad/BlinkLinMulT/blob/main/docs/data.md
- **[T]** https://github.com/fodorad/BlinkLinMulT/blob/main/docs/training.md
- **[H]** Hugging Face model card: https://huggingface.co/fodorad/blink_detection

**blinklint-union (1.x, sequence model)**
- **[P] §3.1 (RT-BENE):** "following the authors' split, subjects with IDS 0, 14, 15, and 16 are used as the test set". So RT-BENE subjects outside those four are training data, and **our RT-BENE folds 0–2 overlap it**.
- **[P] §4.6, Table 6 caption:** "The model is trained on the union of the train subsets of these datasets" = TalkingFace, RT-BENEseq, EyeBlink8, RN15, RN30. **[P] §4.6 text:** TalkingFace "is used only for" testing (also the Table 7 note in §4.7).
- **[H]:** the released 1.x `*-union` weights are only described as trained on "public blink corpora", with no corpus named.
- **[R]:** the 1.x models "see data they never trained on, including MPEblink". This implies MPEblink was not in their training, but gives no corpus list or splits.
- **Not confirmed:** that the released weights are the §4.6 paper model.
- **Use:** **no soft labels on RT-BENE** (training overlap, [P] §3.1 + §4.6), **none on MPEblink** (released training set unconfirmed). Not run on RT-BENE (the numbers would be contaminated). On MPEblink val: published baseline only, marked "training data unconfirmed".

**blinkcnn (2.x, frame model)**
- **[R], data table:** the "train" roles are CEW, MRL-Eye, RN15, RN30 and HUST-LEBW; MPEblink is "eval only". [R] says the splits are "subject-disjoint". **[R] does not say explicitly that the released blinkcnn weights come from exactly this table**: that is our reading of the "train" roles.
- **[D]:** "RT-BENE / RT-GENE and ZJU were used in the 1.x paper and are **not** part of the v2 benchmark". [D] lists "MPEblink 2.0" in its corpus table with no role, and says TalkingFace is "held out entirely as a test set".
- **[T], config table:** "`all.yaml` | TalkingFace, RN15, RN30, HUST-LEBW, MPEblink | the union experiment". This **contradicts [R]** ("eval only") for MPEblink, and [D] for TalkingFace. The repo does not resolve it.
- **Use:** **no soft labels on MPEblink** ([R] vs [T] contradiction). RT-BENE is allowed by [D], but **not run** (Menna, 2026-12-04): RT-BENE only has 60x36 patches, not its 64x64 RGB square crop, so the result is not comparable. MPEblink val: published baseline in the Colab table. UTA-RLDD: allowed (not named in [P], [R], [D], [T] or [H]).

Neither model ever runs on MPEblink test or RT-BENE fold 3.

### UTA-RLDD (read from the dataset site and arXiv 1904.07312, 2026-12-04)
- 60 participants, all adults (ages 20–59). 180 videos of about 10 minutes, under 30 fps. 111.3 GB in 5 folds of 12 people (10 zips `Fold1_part1.zip` … `Fold5_part2.zip`).
- Labels are **per video only**: 0 alert / 5 low vigilant / 10 drowsy, self-reported. **No blink labels.**
- Licence not stated: cite the paper. Only 36 of 60 participants allowed their faces in publications, so **no RLDD frame or crop appears in any report or slide**.
- Use: unlabelled data for teacher soft labels (`blinkcnn` and our teachers; neither trained on it). No children.
- Handling (Menna's rules): Colab only, one zip at a time. The zip is listed first and only video files are extracted (`safe_video_members`); everything else is reported and never run. Nothing from RLDD goes to the laptop. Per frame: float16 features + blendshapes + 64x64 eye crops as JPEG q85, no 60x36. All RLDD outputs together stay **under 4 GB** on Drive (`ml/notebooks/blink_v2_rldd_colab.py` stops after 2 videos if the estimate is over).

### Researcher's Night (RN15 / RN30), checked 2026-12-04
- Recorded at the public event "Researcher's Night 2014": 107 videos, 223k frames, 640×480. **The ages of the people are not stated, so it is not confirmed to include children.**
- **No direct download**: the paper says to request access from the original authors. Not requested.

## Notes on MPEblink
- Source: Zeng et al., "Real-Time Multi-Person Eyeblink Detection in the Wild for Untrimmed Video", CVPR 2023.
- Paper metrics: Inst-AP (instance detection/tracking) and Blink-AP at temporal IoU 0.5/0.75. We use it only to test our blink model on unseen people, cameras and conditions; we report event-level F1 / false alarms in addition, using the same code as RT-BENE.
- Split verified from the zip listing (train 423 / val 128 / test 135 clips, see "MPEblink (Colab…)" below). Resolution varies per clip (most 1920 wide; top: 1920×804, 1920×1080, 1920×800; 14 clips 3840×2160; 13 clips 720×400). Frame rate: not verified yet (the scores-file cell reads it per clip if the zip is still on Colab).
- Do not upload the raw videos to Drive or share the processed crops outside the team and supervisor.
- The shipped model is derived from MPEblink; non-commercial use only (`app/android/app/src/main/assets/blink_k5.tflite` = mpb-cnn-k5-001 and `blink_k9.tflite` = t2-s9-a07-seed1, both trained on CC BY-NC-SA 4.0 data).

## Download log
| Date | Dataset | Files + sha256 | Size | By | Notes |
|---|---|---|---|---|---|
| 2026-10-23 | CEW warped faces 100×100 + eye patches 24×24 (Google Drive) | 2 `.rar` archives — **sha256 not recorded** (archives no longer on disk when checked) | page: ≈ 7.6M + ≈ 2.6M | Shaimaa | extracted to `ml/data/raw/cew/dataset_B_Facial_Images/` and `dataset_B_Eye_Images/`; re-download and run the check to add their sha256 |
| 2026-10-23 | CEW raw faces (Google Drive, from the official page) | `dataset_B_FacialImages_highResolution.rar`, sha256 `25c1eb8572a8755b87106a4bfea7f2dd89c1abaab95196eee51d43de9f8c6b48` (page gives no checksum); `ml/manifests/cew.csv` | 21,758,060 bytes | Shaimaa | downloaded by hand, extracted to `ml/data/raw/cew/`; `python ml/scripts/check_local_dataset.py cew` |
| 2026-10-23 | MRL Eye (Kaggle mirror akashshingha850/mrl-eye-dataset) | zip **sha256 not recorded** (zip not kept); no manifest | — | Shaimaa | extracted to `ml/data/raw/mrl/data/`; `python ml/scripts/check_local_dataset.py mrl --name-field 0 --name-field 2 … --name-field 7` |
| — | MPEblink (Zenodo 7754768) | `MPEblink.zip`, md5 `c4a596ba4ebc249c069137aef9eb8811` | 21,636,349,225 bytes | — | to be downloaded on Colab only (not on laptops) |
| 2026-10-23 | Children blink 45 (Mendeley vyb5fv6ppp v1) | `DATA_S~1.XLS` (only file), sha256 `776213e336150600b33afbbc686e3b0ecc9b924a54b123a2bb222bf1183c46b5` = sha256 shown by the Mendeley API; manifest `ml/manifests/children_blink_45.csv` | 44,893 bytes | Menna | public-files download URL from the Mendeley API → `ml/data/raw/children_blink_45/` |
| 2026-10-23 | Cilia/Carette eye-tracking (Figshare 20113592 v1) | `Eye-Tracking Dataset.zip` (only file), md5 `76b48bb15197a75c9ff9231d4ccb4f58` = Figshare `computed_md5`; sha256 `a3b9341e48a7f57f3a51dd2bc0074642273ce701c3052a92430ba0bd14e80c66`; inside: 25 × `Eye-tracking Output/<n>.csv`, `Metadata_Participants.csv`, `Citation.txt` — sizes + hashes per file in `ml/manifests/cilia_eyetracking.csv`. 2026-10-24: md5 re-checked, zip moved to `ml/data/raw/cilia/` and extracted there (25 CSVs = 699.7 MB uncompressed) | 146,058,143 bytes | Menna | `ndownloader.figshare.com` → `ml/data/raw/cilia/` |
| 2026-10-21 | RT-BENE (Zenodo 3685316) | 35 files (17 × `sXXX_noglasses_eyes.tar` + 17 × `sXXX_blink_labels.csv` + `rt_bene_subjects.csv`); size + md5 checked against Zenodo; sha256 per file in `ml/manifests/rt_bene.csv`. `rt_bene_subjects.csv` sha256 `164e04e2529e6f021b458af52a5a0e5d969341ba77001603e10daebc1145d246` | 936,997,230 bytes | Menna | `python ml/scripts/download_rt_bene.py` → `ml/data/raw/rt_bene/` |
| 2026-11-02 | FFHQ Glasses Detection labels (Zenodo 10.5281/zenodo.14252074) | zip sha256 not recorded; no manifest | 10.0 MB unpacked (16,923 × `.json`) | Menna | extracted by hand to `ml/data/raw/FFHQ_Eyeglasses_Detection_labels/`; each file is labelme 5.2.1 JSON whose `imagePath` is e.g. `00005.png` (FFHQ index). Assumption, not checked: an index without a file = no glasses box; because labels are semi-automatic, some of those images may still show small glasses **Deleted from Menna's laptop 2026-11-03** (Menna reported it; not used, the glasses classifier was dropped). |
| 2026-11-02 | FFHQ metadata JSON `ffhq-dataset-v2.json` (from NVIDIA's Google Drive) | size 267,793,842 and md5 `425ae20f06a4da1d4dc0f46d40ba5fd6` both equal the values in NVIDIA's `download_ffhq.py`; sha256 not recorded | 267,793,842 bytes | Menna | `download_ffhq.py` could not fetch it (Drive now answers with a "Virus scan warning" page that the script no longer handles) → downloaded by hand with `curl.exe -L` from `drive.usercontent.google.com/download?id=…&confirm=t` into `ml/data/raw/ffhq/`. **Thumbnails 128×128 not downloaded:** the script gets a Google sign-in page for the PNGs (0 files saved) and the official Drive folder says "Access denied"; access requested 2026-11-02 23:32, no answer yet **Deleted from Menna's laptop 2026-11-03** (Menna reported it; not used, the glasses classifier was dropped). |

## RT-BENE statistics (official split)
Computed 2026-10-21 by `python ml/scripts/rt_bene_stats.py --count-tars` from the downloaded files. Labels: 0 = open, 1 = blink, 0.5 = uncertain (dropped).

Split file `rt_bene_subjects.csv` columns: index, labels CSV, left dir, right dir, split, fold. One label row = one frame; each frame has a left and a right eye patch PNG in the tar (so eye-patch images = 2 × frames).

| Split | Folds | Subjects | Frames (all) | Label 0.5 (dropped) | Frames kept | Open | Blink | Blink % of kept | Open : blink |
|---|---|---|---|---|---|---|---|---|---|
| training | 0, 1, 2 | 12 | 80,667 | 5,358 | 75,309 | 72,446 | 2,863 | 3.80 % | 25.30 : 1 |
| validation | 3 | 4 (s000, s011, s015, s016) | 33,470 | 1,429 | 32,041 | 30,347 | 1,694 | 5.29 % | 17.91 : 1 |
| **used total** | 0–3 | **16** | **114,137** | 6,787 | **107,350** | 102,793 | 4,557 | **4.24 %** | 22.56 : 1 |
| discarded (not used) | −1 | 1 (s006) | 7,710 | 570 | 7,140 | 6,481 | 659 | — | — |

Folds: 0 = s001, s002, s008, s010 · 1 = s003, s004, s007, s009 · 2 = s005, s012, s013, s014 · 3 = s000, s011, s015, s016.

Notes:
- Strong class imbalance (≈ 1 blink per 22.6 open frames after dropping 0.5) → use class weights / balanced sampling and report F1 / PR-AUC, not accuracy.
- s008: tar has 6,272 PNGs per eye but the CSV has 6,265 rows → 7 frames without a label; ignore unlabeled frames.
- Every other subject: PNG count per eye = label rows.

## Children data
Two open datasets used **only as reference values** for children's blink behaviour (e.g. what "low blink rate" means for the decision engine). They contain no face images or videos and are not used to train any model. All numbers below were computed 2026-10-23 by `python ml/scripts/children_blink_stats.py` from the downloaded files (nothing from the papers). Data stays in `ml/data/raw/` (gitignored).

### Licences (as shown on the dataset pages, read 2026-10-23 through each site's API before download)
- **Mendeley 10.17632/vyb5fv6ppp.1** — "Blinking and its relationship with the ocular surface and digital device use in school aged children" — Chidi-Egboka N.C., Jalbert I., Wagner P., Golebiowski B. (UNSW Sydney), published 2021-07-19. Licence **CC BY 4.0 (Creative Commons Attribution 4.0 International)**, page text: *"You can share, copy and modify this dataset so long as you give appropriate credit, provide a link to the CC BY license, and indicate if changes were made, but you may not do so in a way that suggests the rights holder has endorsed you or your use of the dataset. Note that further permission may be required for any content within the dataset that is identified as belonging to a third party."*
- **Figshare 10.6084/m9.figshare.20113592.v1** — "Eye-Tracking Dataset to Support the Research on Autism Spectrum Disorder" — Cilia F., Carette R., Elbattah M., Guérin J.-L., Dequen G., published 2022-06-22. Licence **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/); no extra terms on the page. Requested citation (also in `Citation.txt`): Cilia, F., Carette, R., Elbattah, M., Guérin, J., & Dequen, G. (2022). Eye-Tracking Dataset to Support the Research on Autism Spectrum Disorder. In Proceedings of the IJCAI–ECAI Workshop on Scarce Data in Artificial Intelligence for Healthcare (SDAIH).
- Both allow research use with attribution → cite both in the report.
- The Mendeley sheet also holds dates of birth and visit dates; never copy per-child rows into the repo, the report or slides — only aggregates.

### (a) Children blink 45 — Mendeley
One sheet (`Sheet1`), 45 rows × 101 columns, one row per child = **per-child summaries only, no blink event times** (checked 2026-10-24; the file is xlsx despite the `.XLS` name). Age 6.10–15.04 y; 25 F / 20 M. Blink columns used: `Ten_minutes_Blinks_per_minute` (automated, 10 min) and `Ten_minutes_InterBlink_Interval_avg_s` (mean interblink interval, 10 min).

Data checks:
- No blink data for 3 children (SM18, SM41, SM51) → n = 42.
- SM82: the 7-min automated blink **count** is 2.58 (not a whole number) and its 10-min mean IBI is 0.30 s with 18.3 blinks/min → the blink columns of this row look shifted; reported with and without it.
- rate × mean IBI / 60 is 0.76 on average (median 0.79, range 0.09–1.40), not ≈ 1 → the IBI average is not simply 60 / rate (probably gaps where no blink/IBI was measured); treat the two measures separately.
- Automated vs manual blink rate over the same 7 min: Pearson r = 0.917 (n = 41, SM82 excluded).

| n | Measure | Mean | SD | Median | Min | Max |
|---|---|---|---|---|---|---|
| 42 (all with data) | Blink rate, blinks/min | 20.59 | 9.52 | 18.50 | 2.40 | 43.30 |
| 42 | Mean interblink interval, s | 2.91 | 2.07 | 2.43 | 0.30 | 12.73 |
| 41 (SM82 excluded) | Blink rate, blinks/min | 20.64 | 9.63 | 18.60 | 2.40 | 43.30 |
| 41 | Mean interblink interval, s | 2.97 | 2.06 | 2.49 | 0.97 | 12.73 |

- Children below 10 blinks/min: **3 / 42 = 7.1 %** (3 / 41 = 7.3 % without SM82) — 2.4, 4.8 and 6.8 blinks/min.
- Normality (Shapiro–Wilk, n = 42): blink rate W = 0.965, p = 0.23 → no evidence against normal (skew 0.49); interblink interval W = 0.755, p < 0.0001 → **not normal**, right-skewed (skew 2.71). Use median / IQR (or log) for IBI, not mean ± SD. Same conclusions with n = 41.
- Spread is large (2.4–43.3 blinks/min) → supports the decision of comparing each child with **their own baseline**, not a fixed threshold.

### (b) Cilia/Carette eye-tracking — Figshare
`Metadata_Participants.csv`: 59 children, 30 TD + 29 ASD. **Only TD children are used**: 30 children, age 3.7–12.9 y, 17 F / 13 M. ASD rows are ignored.

How blink events were counted (SMI BeGaze sample export, one row per sample):
- Right eye only (`Category Right`, `Index Right`): 8.csv and 13.csv have no left-eye columns. The 25 CSVs use 8 different column layouts; only `RecordingTime [ms]`, `Trial`, `Participant`, `Category Right`, `Index Right` are read.
- One blink event = consecutive samples with `Category Right == Blink` and the same `Index Right`; duration = from the first blink sample to the first sample after it.
- Sample step: median 19.9 ms (5–95 %: 16.7–44.0 ms) → about 50 Hz; durations are only accurate to about one sample (~20 ms).
- The same `Trial` of one child can contain recordings far apart in time (taking first-to-last sample time gave up to 1,440 "minutes" for one recording, and blink "events" of up to 84 min) → samples are cut into segments at gaps > 1 s; minutes = sum of segment lengths.
- Some files repeat the same recordings: 8.csv and 11.csv have the same samples (time, participant, category; 11.csv has more columns), and 7.csv overlaps them (same stimulus). 225 of 1,994 segments were already counted in an earlier file and were skipped.
- Result: 185 child × experiment recordings, 30 children, 22 experiments, 230.4 min total (median 0.87 min per recording, max 7.90 min). Experiments are short (≈ 1 min) → rates per recording are noisy.
- 2 recordings flagged and excluded (> 60 events/min, tracking flicker): child 52 in exp 3 (111/min) and exp 23 (214/min).

Blink events per minute (all events, then only events lasting 50–500 ms):

| Age | Children | Recordings | Minutes | Mean ± SD, all events | Median | Mean ± SD, 50–500 ms only | Median |
|---|---|---|---|---|---|---|---|
| 3–5 | 9 | 52 | 65.8 | 13.4 ± 8.1 | 11.8 | 8.5 ± 6.7 | 7.4 |
| 6–8 | 12 | 77 | 92.2 | 12.9 ± 10.8 | 9.8 | 10.3 ± 9.4 | 7.3 |
| 9–12 | 9 | 54 | 70.6 | 15.1 ± 12.8 | 10.9 | 12.8 ± 11.8 | 8.9 |

Per child (all that child's recordings pooled, all events): 3–5 y mean 13.46 ± 2.58 (10.66–18.56); 6–8 y 11.54 ± 5.43 (3.44–22.58); 9–12 y 15.14 ± 10.19 (3.28–34.85) blinks/min. Age groups are [3, 6), [6, 9), [9, 13) years.

Blink-event duration (3,144 events, TD, unique segments, flagged recordings excluded): p5 = 80 ms, p25 = 100, **median 167**, p75 = 484, p95 = 2,270, p99 = 6,116, max 48,916 ms.

| Duration | 0–50 ms | 50–100 | 100–150 | 150–200 | 200–300 | 300–400 | 400–500 | 500–1000 | 1–2 s | > 2 s |
|---|---|---|---|---|---|---|---|---|---|---|
| Events | 0 | 798 | 661 | 293 | 230 | 217 | 176 | 309 | 262 | 198 |
| % | 0.0 | 25.4 | 21.0 | 9.3 | 7.3 | 6.9 | 5.6 | 9.8 | 8.3 | 6.3 |

- **Flag < 50 ms: 0 events** (shortest TD event 54 ms; p1 = 73 ms — the exported blink events seem to have a built-in minimum length).
- **Flag > 500 ms: 769 events (24.5 %)** — for a screen eye tracker these are mostly look-away / lost tracking, not real blinks. So "all events" rates overestimate blinks; the 50–500 ms column is the better estimate.

### (c) Cilia gate (2026-10-24, `python ml/scripts/cilia_blink_gate.py`)
Gate from Decision 2026-10-24: usable blink events for ≥ 20 TD children. Aggregates only. Definitions differ slightly from (b): a blink event is any run of consecutive `Category Right == Blink` samples (no split on `Index Right`), and nothing is excluded (no 50–500 ms filter, no flicker exclusion); same gap split (> 1 s) and duplicate-segment skip.

- Licence re-read 2026-10-24 from the Figshare API record of the DOI: `CC BY 4.0`, https://creativecommons.org/licenses/by/4.0/, not embargoed, no other terms in the description. The figshare.com page itself returned HTTP 202 (bot check) to the script, so the HTML page text was not read.
- Column names differ from the usual wording: time = `RecordingTime [ms]` (no `Timestamp`), categories = `Category Right` / `Category Left` (no `Eye Movement Category`), children = `Participant` = `ParticipantID` in `Metadata_Participants.csv` (no `Participants.csv`). Values of `Category Right`: Fixation, Saccade, Blink, `-`, Separator (+ 1 `Left Click` row in 17.csv). `Unidentified(Neg)` / `Unidentified(Pos)` rows ignored.
- Sampling: median step 19.9–20.0 ms (≈ 50 Hz) in 17 files, 16.7 ms (≈ 60 Hz) in 8 files (3, 7, 8, 11, 17, 20, 23, 25 — 8 and 11 are the same data).
- All 25 files: 2,252,943 rows, 374,843 Blink rows (right eye). 3,523 segments, 530 skipped as duplicates. 2 children of the metadata (both ASD) have no recordings.

Is "Blink" a blink or tracking loss? (all children, all files)
- Gaze point = 0 on 97.3 % of Blink rows → "Blink" = samples where the tracker lost the pupil/gaze.
- In the 19 files with a pupil column: pupil 0/NaN on 41.8 % of Blink rows, and the pupil value is repeated from the previous row on 85.7 % (the exporter holds the last value; it is not a measurement). Fixation rows have pupil 0/NaN on ≤ 0.62 % per file.
- Time gaps between samples (> 3 × median step, ≤ 1 s): 12,161 gaps = 25.6 min in total; 3,436 of them (4.3 min) have no Blink row on either side, so some tracking loss is not labelled Blink.
- So Blink rows mark **loss of the eye**: real blinks plus look-aways / lost tracking. Durations help: 0 % of events < 50 ms, 25.2 % > 500 ms for usable TD children (median 167 ms), and the > 500 ms ones are most likely not blinks.

Gate result (TD children only):

| | Value |
|---|---|
| TD children in metadata / with data | 30 / 30 |
| ≥ 3 min of data | 29 |
| ≥ 20 blink events | 28 |
| **Usable (both)** | **28 → PASS** (≥ 20 needed) |
| Usable: minutes per child | median 7.67 (3.26–19.62) |
| Usable: age | 3.7–12.8 y |
| Usable: blinks/min, mean ± SD | 14.00 ± 6.48 |
| Usable: blinks/min, median (IQR) | 12.51 (10.11–16.48) |
| Usable: blinks/min, range | 5.57–34.55 |
| Usable: blink events / median duration | 3,217 / 167 ms |

Not tuned to any published value. The rate counts every Blink run, including look-aways, so it is not a clean blink rate; per child data are short (≈ 1-min clips, median 7.7 min per child) in a lab eye-tracking task, not phone use. Per-child table: printed by the script only, not stored here.

### (d) Cilia cleaned rates (2026-10-28, `python ml/scripts/cilia_clean_rates.py`)
Cleaning rule = Decision 2026-10-28, fixed before any cleaned rate was computed; not changed after seeing the numbers. TD children only (30), right eye, same loading / de-duplication / > 1 s segment split / untagged-gap definition as (c) (imported from `cilia_blink_gate.py`). Aggregates only; per-child tables are printed by the script and not stored.

- **A (primary):** Blink run 50–500 ms = blink (counted); > 500 ms = not visible (not counted, its time removed from observation); < 50 ms = noise (dropped). Untagged tracking-loss gaps (> 3 × median step, ≤ 1 s, no Blink on either side) removed from observation.
- **B (sensitivity):** every Blink run counted; only untagged gaps removed.
- **C (sensitivity):** as A, but only 100–500 ms runs counted.
- Inter-blink intervals (onset to onset) only inside stretches with nothing removed; IBI CV = SD / mean of a child's IBIs, for children with ≥ 5 IBIs.
- Usable child = ≥ 3 min observed and ≥ 20 blinks (filter not relaxed).
- TD Blink runs by state: 2,426 blink (50–500 ms), 811 not visible (> 500 ms), 0 noise (< 50 ms). 1,994 TD segments, 225 duplicates skipped.

| Def. | Usable TD | Observed min (all TD) | Time removed | Blinks/min mean ± SD | Median (IQR) | Min–max | IBI CV, median over children (IQR) |
|---|---|---|---|---|---|---|---|
| **A** | **27 / 30** | 203.6 | 11.6 % | **12.42 ± 6.83** | **10.26 (8.38–14.59)** | 5.16–34.95 | 1.16 (0.84–1.36), n = 27 |
| B | 28 / 30 | 229.2 | 0.5 % | 14.10 ± 6.55 | 12.66 (10.12–16.66) | 5.61–35.08 | 1.10 (0.91–1.28), n = 28 |
| C | 18 / 30 | 203.6 | 11.6 % | 9.45 ± 5.08 | 8.57 (5.01–12.40) | 3.42–21.36 | 1.21 (0.96–1.34), n = 17 |

By age stratum (usable / TD children in the stratum; blinks/min over usable):

| Def. | 3–5 y | 6–8 y | 9–12 y |
|---|---|---|---|
| A | 8 / 9: 10.59 ± 2.41, median 10.45 (9.38–11.49) | 11 / 12: 11.02 ± 5.11, median 10.24 (7.34–13.54) | 8 / 9: 16.17 ± 10.36, median 14.82 (8.10–21.17) |
| B | 9 / 9: 13.27 ± 2.07, median 12.29 (12.04–15.14) | 11 / 12: 12.26 ± 5.09, median 11.70 (9.18–15.21) | 8 / 9: 17.55 ± 10.19, median 16.85 (9.07–24.13) |
| C | 4 / 9: 10.52 ± 2.75, median 10.22 (8.63–12.11) | 9 / 12: 7.89 ± 3.71, median 7.68 (4.99–9.51) | 5 / 9: 11.40 ± 8.06, median 9.81 (4.33–18.08) |

Does the child ranking depend on the rule? Spearman ρ of per-child blinks/min:
- A vs B: ρ = 0.933 (usable in both, n = 27, p = 1.4e-12); 0.921 over all 30 TD.
- A vs C: ρ = 0.831 (usable in both, n = 18, p = 2e-05); 0.658 over all 30 TD.

Reading (no tuning done):
- Definition A keeps 27 usable TD children (≥ 20 → the gate still holds after cleaning). Under C only 18 children reach 20 blinks — C is a sensitivity check, not the gate.
- Cleaning lowers the mean rate from 14.10 (B) to 12.42 blinks/min (A) and removes 11.6 % of the recorded time; the child ranking stays very similar between A and B (ρ ≈ 0.93), less so for C.
- IBI CV ≈ 1.1–1.2 (median): intervals are very irregular within a child (CV = 1 is what a random Poisson process gives), so a rate from a short window will be noisy — relevant for the detector's observation time.
- 6–12 y (LOOKA's age range) = 19 usable children under A; 3–5 y are outside the target range.
- "Not visible" is estimated by duration (> 500 ms), not detected — say so in the paper.

### Limits (state in the report)
- Neither dataset is phone-camera video: (a) is a head-mounted eye tracker, (b) a screen eye tracker watching short clips/pictures in a lab. Use them for **ranges**, not as test data for our model.
- (b) recordings are ≈ 1 min each and the 9–12 group has 9 children → wide spread; the TD group is a control group of an autism study.
- (a) and (b) disagree in level (about 20 vs about 13 blinks/min, different devices, tasks and blink definitions) → the decision engine keeps the per-child baseline.

## Eye-patch crop (all blink datasets)
`ml/scripts/eye_crop.py` reproduces the RT-GENE crop that produced the RT-BENE patches (`get_eye_image_from_landmarks`, github.com/Tobias-Fischer/rt_gene): rotate so the eye-centre line is horizontal; box width = 2 × eye-corner distance (margin_ratio 1.0), height = width × 36/60, centred on the corner midpoint; resize to 60×36 (cubic). Corners from MediaPipe Face Mesh 33/133 (right eye) and 362/263 (left eye) = 68-pt 36/39 and 42/45. RT-BENE PNGs checked: 60×36 RGB.

## MPEblink (Colab, `ml/notebooks/prepare_mpeblink_colab.ipynb`)
Checked 2026-10-21 from the Zenodo API and the zip's central directory (read remotely with HTTP range requests; the 21.6 GB zip was not downloaded locally):
- One file `MPEblink.zip`, md5 `c4a596ba4ebc249c069137aef9eb8811` (matches Zenodo).
- 1,372 files: 686 × `MPEblink/<split>/<id>/video.mp4` + 686 × `annotation.json`. Clips: train 423, val 128, test 135. Videos 21,455,253,827 bytes, annotations 875,989,289 bytes.

Label format (from 3 sample files + the official converter `tools/dataset_converters/mpeblink_build_raw_frames_dataset.py` in github.com/wenzhengzeng/MPEblink):
- `length`, `width`, `height` per clip; `person0…N` each with `bbox[f]` = `[x, y, w, h]` or `null` (not visible), `landmark[f]` = 68 × `[x, y, z]`, `blink` = list of `[start, end, value]`.
- Frames are 0-based; frame f is a blink if start ≤ f ≤ end (inclusive) — same as the official `blinks_binary`.
- The 3rd value is not used by the official converter/evaluator and is undocumented (all 0 in the samples seen; the notebook prints its distribution over all clips).
- One label per person per frame (both eyes), no 0.5 class.

Pipeline: per labelled person-frame, MediaPipe Face Landmarker (mediapipe 1.1.1, float16 `face_landmarker.task`) on a 1.6× padded square around the labelled box; face with IoU ≥ 0.3 to the label box is used; eyes cut with `eye_crop.py`. Since 2026-11-03 the landmarker also returns blendshapes and every row carries `bs_blink_left` / `bs_blink_right` (MediaPipe `eyeBlinkLeft` / `eyeBlinkRight` of the matched face, float16, 0 = open · 1 = closed, NaN when there is no matched face) — the input of the blendshape-threshold baseline (decision 2026-11-03). Checked only with a scripted stand-in for MediaPipe (`ml/blink/test_mpeblink_notebook.py`); not yet run with the real model or on Colab. Output on Drive `My Drive/looka/mpeblink_processed/`: `frames/<split>/<id>.npz` (patches + per-row labels), `blink_labels.json`, `annotation_stats.json`, `summary.json`, `logs/`. Videos stay on the Colab temp disk and are deleted after each clip.

Local pipeline test (2026-10-21, 2 small clips train/128 + test/75, not dataset statistics): 794 person-frames, MediaPipe ok 733, 5,118,556 bytes output. Seen: low-resolution clips give small eye crops (e.g. train/128 is 720×302, eye crop ≈ 17–22 px wide → upscaled to 60), and the far eye of a turned face can be < 6 px. `eye_w_left/right` is stored so a minimum size can be chosen later.

Full-run results (Colab, finished 2026-11-03; step-5 table pasted by Menna, numbers as printed):

| Split | Clips | Person-frames | MediaPipe ok | No face | Other face | Crop fail | Patches open | Patches blink | Blink % | Smaller eye box px (p10/p50/p90) |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 135 | 133,828 | 105,968 (79.2 %) | 27,455 | 248 | 157 | 97,008 | 8,960 | 8.46 % | 14.3 / 49.1 / 116.6 |
| train | 423 | 480,773 | 394,756 (82.1 %) | 84,021 | 1,491 | 505 | 361,963 | 32,793 | 8.31 % | 17.6 / 48.4 / 96.9 |
| val | 128 | 151,562 | 122,444 (80.8 %) | 28,322 | 631 | 165 | 114,569 | 7,875 | 6.43 % | 19.0 / 47.1 / 103.3 |
| total | 686 | 766,163 | 623,168 (81.3 %) | 139,798 | 2,370 | 827 | 573,540 | 49,628 | 7.96 % | |

- Drive folder `My Drive/looka/mpeblink_processed/`: 1,375 files, 5,275,924,702 bytes (5.28 GB); no videos on Drive.
- The run was interrupted once (Colab disconnected at 15:39) and resumed: 540 clips were already saved, the other 146 were processed in the second session (the notebook skips finished clips).
- Blendshape check on 5 test clips (test/1, 10, 100, 101, 102; Menna's check cell): no NaN among status-0 rows and NaN on every other row, as intended. Medians of `eyeBlinkLeft` on blink vs open frames: 0.35 vs 0.12, 0.43 vs 0.21, 0.47 vs 0.36, 0.11 vs 0.09, 0.31 vs 0.19 — the two overlap and the open-frame level differs a lot between clips, so a single fixed threshold is expected to be weak (5 clips only; the real number comes from `ml/blink/baseline_mediapipe.py`).
- MediaPipe misses about 1 in 5 labelled person-frames ("No face"): those frames are NOT in the eye-patch set, so any result on these patches is "on frames where MediaPipe finds the face". The app has the same limit (it also uses MediaPipe first).
- Small eyes: 10 % of the usable rows have the smaller eye box under ≈ 14–19 px (it is upscaled to 60 px wide). Report results also with a minimum eye size (the baseline script uses ≥ 20 px as a second row).
- Not verified: whether the official splits are subject-disjoint (MPEblink clips come from movies; the same actor may appear in more than one split). State this in the report.

Alignment check (2026-11-03, `--lag-scan` on val, run by Menna's laptop session): PR-AUC by frame shift -6..+6 = 0.056, 0.060, 0.067, 0.077, 0.086, 0.090, **0.091 at 0**, 0.085, 0.073, 0.065, 0.060, 0.057, 0.056 — the peak is at 0, so labels and frames are aligned; the weak baseline (mp-001) is not a frame-offset bug.

Scores file for the baseline (`mediapipe_scores.npz`, made on Colab from `frames/val` + `frames/test`, status-0 rows, no images): columns `split, clip, person, frame, blink, bs_left, bs_right, eye_w_min` (+ `fps_clip`, `fps_value` if the zip was still on the Colab disk). Copy it to `ml/data/mpeblink/` on the laptop (gitignored) and run `python -m ml.blink.baseline_mediapipe --scores ml/data/mpeblink/mediapipe_scores.npz --run-id mp-001`.

## Notes on CEW
Checked 2026-10-23 on the official page (link in the table):
- Three downloads on Google Drive, all `.rar`: raw face images with background, original resolution (≈ 20M); warped faces 100×100 (≈ 7.6M); eye patches 24×24 centred on the eye (≈ 2.6M). Archive file names, folder structure and exact image count are not stated on the page.
- Terms (quoted): "The dataset is provided for research purposes to a researcher only and not for any commercial use." and "Please do not release the data or redistribute this link to anyone else without our permission." No access form described. Contact: {x.tan, f.song}@nuaa.edu.cn.
- Cite: F. Song, X. Tan, X. Liu, S. Chen, "Eyes Closeness Detection from Still Images with Multi-scale Histograms of Principal Oriented Gradients", Pattern Recognition, 2014.
- Download 2026-10-23 (raw faces): `dataset_B_FacialImages_highResolution.rar` → one folder `dataset_B_FacialImages_highResolution/` with **1,192 JPGs, all named `closed_eye_*`** (e.g. `closed_eye_0001.jpg_face_1.jpg`; some names contain `.BMP_face`). Archive listing (Windows `tar -tf`) also has 1,192 images and no open-eye files, so the extraction is complete. 1,192 = the page's closed-eye count. **The 1,231 open-eye (LFW) faces are not in this archive**; the page does not say where they are. The open faces are in the other two archives (below).
- Counts by `python ml/scripts/check_local_dataset.py cew` (2026-10-23, image files only; `Thumbs.db` not counted):

| Archive (extracted folder) | Folder | Images |
|---|---|---|
| warped faces 100×100 (`dataset_B_Facial_Images/dataset_B_FacialImages/`) | `OpenFace` | 1,231 |
| | `ClosedFace` | 1,192 |
| eye patches 24×24 (`dataset_B_Eye_Images/dataset_B_Eye_Images/`) | `openLeftEyes` / `openRightEyes` | 1,231 / 1,231 |
| | `closedLeftEyes` / `closedRightEyes` | 1,192 / 1,192 |
| raw faces, original resolution (`dataset_B_FacialImages_highResolution/…/`) | (one folder, all `closed_eye_*`) | 1,192 |

- Two-class CEW = **1,231 open + 1,192 closed = 2,423 faces** (49.2 % closed), matching the page. Raw high-resolution faces exist only for the closed class, so the external test uses the 100×100 faces (MediaPipe + `eye_crop.py`) and/or the 24×24 patches. Image sizes not checked by the script.
- The 100×100 folder also has `EyeCoordinatesInfo_OpenFace.txt` (1,231 lines) and `EyeCoordinatesInfo_ClosedFace.txt` (1,192 lines): file name + 4 numbers per line (e.g. `Aaron_Guiel_0001.jpg 30 39 71 45`). Meaning not stated on the page (probably eye positions — verify before use).
- Plan: raw faces are the main file (our pipeline crops eyes with MediaPipe + `eye_crop.py`); eye patches optional. After extracting: `python ml/scripts/check_local_dataset.py cew` (sha256 manifest + images per folder), then record the real counts here.

## Notes on MRL Eye
- 2026-10-23: original site `mrl.cs.vsb.cz` not reachable (HTTPS connection refused, HTTP and HTTPS time out). Downloaded instead from the Kaggle mirror https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset ("forked version"; its readme also cites another Kaggle fork, imadeddinedjerarda/mrl-eye-dataset, and links the original zip `mrlEyes_2018_01.zip`).
- Mirror content (`ml/data/raw/mrl/data/`): `train|val|test` × `awake|sleepy` PNG folders + `readme.md`, `labels.txt`, `get_info.py`, `split_data.py` (uploader scripts: read, not run).
- File name: `s0001_01842_0_0_1_0_0_01.png` → 8 fields split by `_` (all 84,898 names). Meanings from `get_info.py` (schema) + `readme.md`; **positions** from the name pattern subject_image_gender_glasses_eyeState_reflections_lighting_sensor. Neither file states the position order; checked against the data:

| Field | Name | Meaning (get_info.py) | Values found | Position check |
|---|---|---|---|---|
| 0 | subject_id | 37 subjects | s0001…s0037 (37) | confirmed (readme: 37) |
| 1 | image_id | unique per image | — | subject+image_id unique for all 84,898 |
| 2 | gender | 0 male, 1 female | 0 = 63,173 · 1 = 21,725 | binary — position not provable from data |
| 3 | glasses | 0 no, 1 yes | 0 = 60,897 · 1 = 24,001 | binary — position not provable from data |
| 4 | eye_state | 0 sleepy (closed), 1 awake (open) | 0 = 41,946 · 1 = 42,952 | **confirmed**: every `awake` file has 1, every `sleepy` file has 0 |
| 5 | reflections | 0 none, 1 small, 2 big | 0 = 66,227 · 1 = 5,962 · 2 = 12,709 | consistent (only 3-valued field) |
| 6 | lighting | 0 bad, 1 good | 0 = 53,630 · 1 = 31,268 | binary — position not provable from data |
| 7 | sensor_id | 01 RealSense 640×480, 02 IDS 1280×1024, 03 Aptina 752×480 | 01 = 70,142 · 02 = 11,992 · 03 = 2,764 | consistent (values 01/02/03) |

- Counts (`check_local_dataset.py`, 2026-10-23) — same as the mirror readme:

| Split (mirror) | awake (open) | sleepy (closed) | Total | Subjects |
|---|---|---|---|---|
| train | 25,770 | 25,167 | 50,937 | 37 |
| val | 8,591 | 8,389 | 16,980 | 37 |
| test | 8,591 | 8,390 | 16,981 | 37 |
| **total** | 42,952 | 41,946 | **84,898** | **37 distinct** |

- **Leakage:** all 37 subjects appear in train, val **and** test (`split_data.py` uses `train_test_split` on individual images, per class). No file is duplicated across splits, but the split is by image, not by subject → **do not use the mirror's split**; make our own subject-wise split with `ml/common/`.
- "awake/sleepy" folders = open/closed eye state (field 4), not a drowsiness label.
