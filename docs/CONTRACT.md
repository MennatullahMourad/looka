# CONTRACT — Eye signals (Part A → Part B)

This is the only interface between Part A (Eye) and Part B (Experience). Part A publishes these; Part B only reads them. Change this file only with both members' agreement. Version: **v0.1 (draft, to confirm)**; v0.2 items in §5, each with its own status.

**When an item counts as agreed** (proposed by Shaimaa 2026-11-21, agreed by Shaimaa, waiting for Menna): only when PROJECT.md â†’ Decisions has a dated line with both names. Approval in chat alone does not count until it is written there. This replaces "PR reviewed by the other member", because the team works directly on `main` since 2026-10-20.

Until Part A is ready, Part B uses the mock emitter in `app/src/eye/mockEye.js` that produces the same shapes.

## 1. Live state — `EyeState` (about once per second)
Delivered from the Kotlin plugin to the web UI as a Capacitor event `eyeState`.

```ts
type EyeState = {
  t: number;                 // unix ms
  reliable: boolean;         // quality guard: false â†’ UI must not judge anything
  reason?: "no_face" | "head_angle" | "dark" | "blur" | "reflection";
  distanceCm: number | null; // null when not reliable
  blinkRatePerMin: number | null;   // rolling 60 s window
  blinkBaselinePerMin: number | null; // child's own baseline this session
  staringSec: number;        // seconds since last blink
  posture: "sitting" | "tilted" | "lying" | "unknown";
  lighting: "ok" | "dark";
  sessionMin: number;        // current screen session length
  visualLoad: number;        // 0–100 daily visual-load index
};
```

## 2. Events — `EyeEvent` (when the decision engine fires)
Capacitor event `eyeEvent`. Decision rules live in Part A; Part B decides how to show them.

```ts
type EyeEvent = {
  t: number;
  type:
    | "too_close"        // distance < 30 cm for â‰¥ N s (persistence)
    | "back_ok"          // returned to a safe distance
    | "low_blink"        // blink rate clearly below the child's baseline
    | "long_stare"       // staringSec over threshold
    | "eyes_tired"       // combined indicator â†’ shorter / audio-only content
    | "eyes_closed_ok";  // used by in-story "close your eyes" breaks
  value?: number;        // e.g. distanceCm for too_close
};
```
Rules every event already respects: persistence, quality gate (never fired when `reliable=false`), cooldown between alerts. Exact numbers: `PROJECT.md` â†’ Decisions.

## 3. Commands — UI → Part A
Capacitor plugin `LookaEye` methods:

| Method | Purpose |
|---|---|
| `start()` / `stop()` | start/stop the foreground camera service |
| `calibrate({ knownDistanceCm })` | per-phone distance calibration |
| `setSchedule({ studyAt, sleepAt })` | transition times (HH:mm, local) |
| `showAlert({ kind })` / `dim({ level })` / `lock({ reason })` | overlay controls used by the transition assistant |
| `unlock({ pin })` | parent PIN unlock (PIN verified locally) |

## 4. Daily summary (for the parent view)
```ts
type DailySummary = {
  date: string;              // YYYY-MM-DD
  screenMin: number;
  eyeBreaks: { done: number; planned: number };
  tooCloseAlerts: number;
  longestSessionMin: number;
  visualLoad: "low" | "medium" | "high";
  storiesFinished: number;
};
```
Only this summary and schedules go to Firebase — never frames or raw signals.

## 5. v0.2 proposal — distance + confidence (DRAFT, not agreed)
Proposed by Shaimaa on 2026-11-02. **§5.1–5.3 agreed by Menna on 2026-11-30**, built in Kotlin and the web on 2026-11-30 (see the table). All numbers below are proposals, not measured values; nothing in the distance work is validated on a real phone yet.

Status of the v0.2 items (2026-11-21, see PROJECT.md â†’ Decisions):
| Item | Status |
|---|---|
| §5.1 `confidence`, `distanceCalibrated` | **agreed** (Shaimaa 2026-11-02 + Menna 2026-11-30); **built** — web 2026-11-30: optional fields in `types.ts`, `eye/confidence.ts` works the same values out when a plugin does not send them; **Kotlin 2026-11-30**: every `eyeState` carries both (`EyeModel.confidenceOf`, same order as the web: not running → `monitoring_blocked`, `reliable=false` → `not_visible`, no child iris scale → `not_sure`, else `confident`; `distanceCalibrated` = child iris scale saved). A state only exists while the service runs, so Kotlin never sends `monitoring_blocked` in a state; the web shows it when no state comes. `not_sure` may later also use the T3 band (t3-001) |
| Â§5.2 distance before calibration (1.17 cm fallback) | **agreed** (Shaimaa + Menna 2026-11-30); **built in Kotlin** (`Distance.fromFocal` with `AVERAGE_IRIS_CM = 1.17` before calibration); the web now shows `not_sure` for it, the "Ø§Ù„Ù…Ø³Ø§ÙØ© Ù…Ø´ Ù…ØªØ¹Ø§ÙŠØ±Ø©" receipt and the parent's calibrate prompt (until a calibrate() succeeds) |
| §5.3 `calibrate()` result | **agreed** (Shaimaa + Menna 2026-11-30); **built 2026-11-30**: 20–60 cm check, ≥15 reliable samples, median scale saved on the phone; the call always **resolves** `{ ok: true, samples }` or `{ ok: false, error }` (`bad_distance` / `not_enough_samples` / `not_reliable` = no reliable frame in the first 5 s / `timeout`). Extra codes from the Android plugin `not_running` (service off) and `replaced` (a newer `calibrate()` started): **agreed** (Shaimaa 2026-12-01; Menna built them), now in §5.3. Web: `CalibrateResult` in `types.ts`; the calibration screen checks `ok` |
| §5.5 `getLockState()` | **agreed** (Menna + Shaimaa, 2026-11-21) |
| §5.6 `setVoiceAlerts()` | **agreed** (Menna + Shaimaa, 2026-11-21) |
| §5.7 `setChildProfile()` | **agreed** (Menna + Shaimaa, 2026-11-21) |
| §5.8 `setPin()` + `unlock()` result | **agreed** (Shaimaa 2026-11-21 + Menna 2026-11-22) |
| §5.9 `setSchedule()` on / off | **agreed** (Shaimaa 2026-11-21 + Menna 2026-11-22); web + Kotlin done |
| §5.10 slower `low_blink` (+ `eyes_tired` change) | **agreed as provisional numbers** (Menna 2026-11-22 + Shaimaa 2026-11-23): 5 min window, 0.6 ratio, 2 min hold, 15 min cooldown, 5 s banner + voice; `eyes_tired` own 15 min cooldown, window restarts empty after rest. Basis is sim-F (simulation, not this exact rule); nothing tested on the A36; **to be checked on the A36 for false alarms in a normal session before the demo** |
| §5.11 alert policy `eyeNudge`, 6-digit PIN, `skipTransition()` | **agreed by Menna and Shaimaa 2026-12-18**, as built in `785fb7c`: `long_stare` and `eyes_tired` = full-screen rest; `low_blink` = banner; `long_stare` threshold 30 s (replaces the 2026-12-01 hint-only text). Rest of §5.11 (too_close hint -> full -> 2-min break, 6-digit PIN, easy PINs refused, 5 wrong -> 1 min wait, `skipTransition`) agreed (Shaimaa 2026-12-01) |
| §5.12 `eyeBattery` | **agreed as provisional numbers** (Menna 2026-11-28 + Shaimaa 2026-12-01). Note: the dark factor (+30 %) is not really active until the dark rule is tuned (`DARK_MEAN` unused, T6); the low-blink factor (+50 %) depends on blink detection that is not yet validated on the phone |
| §5.13 long break (no PIN) | **agreed as provisional rules** (Menna 2026-11-29 + Shaimaa 2026-12-01). Note: the `stares` reason depends on `long_stare`, i.e. on validated blink detection |
| §5.14 `setExceptions()`, `getInstalledApps()` (monitor every app + parent exceptions) | **agreed** (Menna 2026-11-30 + Shaimaa 2026-12-01); built: web card (cloud) + Kotlin (`AppExceptions.kt`, usage access) 2026-11-30 |
| §5.11 too_close timing (hint → full screen) | **agreed** (Menna + Shaimaa 2026-12-05) as built in `1bf22ee`: full screen = end of Looka's line + 5 s, cap 15 s from the hint; voice off stays 5 s. Android with LOOKA in front: agreed **in principle** (Shaimaa 2026-12-05); needs a new plugin method, its exact text goes to Shaimaa **before** it is built |
| §5.15 `getPendingReceipts()`, `ackReceipts()` (alert receipts from the background) | **agreed** (Menna + Shaimaa 2026-12-05); built in `c3afd31` (Kotlin `AlertReceipts.kt`, web `eye/nativeReceipts.ts`); not tested on the A36 |
| Agreement rule (top of this file) | **agreed** (Shaimaa 2026-11-21 + Menna 2026-11-22) |

### 5.1 New / clarified `EyeState` fields
```ts
type EyeStateV02Additions = {
  confidence: "confident" | "not_sure" | "not_visible" | "monitoring_blocked"; // states from Decision 2026-10-28; names are new
  distanceCalibrated: boolean; // true after a successful calibrate() with the child's own iris
  // distanceCm: number | null  — unchanged type; null rule clarified below
};
```

### 5.2 When `distanceCm` is a number or `null`
| Situation | `distanceCm` | `too_close` / `back_ok` |
|---|---|---|
| calibrated and `reliable=true` | number (cm) | allowed |
| `reliable=false` (any `reason`) | `null` (as in v0.1) | never fired (as in v0.1) |
| not calibrated (`distanceCalibrated=false`) and `reliable=true` | number (cm) from the adult average iris 1.17 cm; `confidence = "not_sure"` | allowed; the alert receipt says "distance not calibrated" |

The not-calibrated row was changed on 2026-11-21 (agreed by Shaimaa, waiting for Menna). It replaces Shaimaa's earlier row ("`null`, never fired, no fallback to an average iris size") and the "instead of assuming an average iris size" part of Decision 2026-10-28 (4):

> **Before calibration (`distanceCalibrated = false`).** Part A estimates `distanceCm` from the camera focal length and the **adult average iris diameter, 1.17 cm**. This value is **not validated for children**: a child's iris size, and therefore the distance, may differ from it. While uncalibrated:
> - `distanceCm` is a number (cm) when `reliable = true`, and `null` when `reliable = false` (as in v0.1).
> - `confidence` is **`not_sure`** for any reading based on the average iris, even when `reliable = true`.
> - `too_close` / `back_ok` may fire, with the same persistence, quality gate and cooldown as after calibration. The alert receipt states "distance not calibrated".
> - The app **prompts the parent to calibrate at first use** (the `/calibrate` screen, face in the circle plus a ruler distance). The prompt repeats until a `calibrate()` succeeds.
>
> **After a successful `calibrate()`**, Part A uses the child's own scale (§5.3), `distanceCalibrated = true`, and distance readings may be `confident`. Distance accuracy is claimed only after the ruler test.

### 5.3 `calibrate()` with the child's own iris
```ts
calibrate(options: { knownDistanceCm: number }): Promise<
  | { ok: true; samples: number }
  | { ok: false; error: "bad_distance" | "not_enough_samples" | "not_reliable" | "timeout" | "not_running" | "replaced" }
>;
```
- `knownDistanceCm`: parent's ruler entry; proposed valid range 20–60 cm, else `bad_distance`.
- Part A collects iris diameters (px) from about 30 frames, keeps only `reliable=true` frames, needs at least 15 (else `not_enough_samples`), and stores `scale = median iris px × knownDistanceCm` on the phone only (`ml/distance/distance.py` → `calibrate_iris_scale`). Distance = `scale / iris px` (`estimate_distance_from_scale`).
- `samples` = number of frames used.
- `not_reliable` (Kotlin, 2026-11-30): no reliable frame at all in the first 5 s â†’ stop early. `not_enough_samples`: some reliable frames, but fewer than 15 when the collection ends; `timeout`: 10 s passed. `not_running`: the eye service is off; `replaced`: a newer `calibrate()` started (both agreed 2026-12-01).

### 5.5 `getLockState()` — added by Menna (2026-11-21), **agreed 2026-11-21** (Shaimaa approved in chat on 2026-11-21; recorded in PROJECT.md Decisions)
```ts
getLockState?(): Promise<{ locked: boolean }>; // optional, like setPin
```
- `locked` = the native lock (2-minute break â†’ PIN) is on, whether it is drawn over another app or hidden because LOOKA is in the front.
- Why: when the parent types the PIN on the native lock overlay while LOOKA is in the background, the web page is still on `/lock` and would ask for the PIN a second time. The web lock page calls `getLockState()` on arrival and when LOOKA comes back to the front, and leaves `/lock` only if it saw `locked: true` earlier in the same visit and now gets `locked: false` (a bare `false` never opens the web lock).

### 5.6 `setVoiceAlerts()` — added by Menna (2026-11-21), **agreed 2026-11-21** (Shaimaa, as written)
```ts
setVoiceAlerts?(options: { on: boolean }): Promise<void>; // optional, like setPin
```
- Spoken alerts (decision 2026-11-21): a 6-year-old may not read an alert, so Looka also says it. The clips are `assets/voice/<id>.mp3` (texts: `assets/voice/lines.json`, the same words as the alert texts). The parent can switch them off in parent settings.
- The web sends the parent's choice on app start and whenever it changes. Part A stores it on the phone (default **on**). When it is on, a native alert / break / lock overlay plays its clip at media volume and briefly ducks other audio. When it is off, the overlays stay silent.
- No eye data is involved. Nothing is sent to Firebase.

### 5.7 `setChildProfile()` — added by Menna (2026-11-21), **agreed 2026-11-21** (Shaimaa, as written)
```ts
setChildProfile?(options: { gender: 'boy' | 'girl' }): Promise<void>; // optional, like setPin
```
- The setup now asks if the child is a boy or a girl (decision 2026-11-21), so the app says «بص» or «بصّي». The web sends the answer after the setup, on app start, and when the parent changes it.
- Part A stores it on the phone. The native overlays then use the girl texts and play `<id>_girl.mp3`. When nothing was sent, they use the boy texts, as before.
- The child's name and pet name are **not** sent: they stay in the web view. Nothing goes to Firebase.

### 5.8 `setPin()` and the `unlock()` result — **agreed** (Shaimaa 2026-11-21, Menna 2026-11-22)
```ts
setPin?(options: { pin: string }): Promise<void>;            // optional
unlock(options: { pin: string }): Promise<{ unlocked: boolean }>;
```
- The PIN is **4 digits** — changed to **6 digits** on 2026-11-28 (Menna; see §5.11, agreed by Shaimaa 2026-12-01).
- Part A stores only a **salted hash** of the PIN, on the phone. The PIN is **never logged** (not in logcat, traces, Firebase or crash reports).
- The PIN is **checked only on the device**. It is never sent off the phone.
- `unlock` returns `{ unlocked: boolean }` (`true` = the PIN matched).
- Already in `app/src/eye/types.ts` and the Kotlin plugin; this section writes the rules into the contract.

### 5.9 `setSchedule()` on / off — **agreed** (Shaimaa 2026-11-21, Menna 2026-11-22)
```ts
setSchedule(options: { studyAt: string; sleepAt: string; studyOn?: boolean; sleepOn?: boolean }): Promise<void>;
```
- `studyOn` / `sleepOn` = the parent's on / off switch for each transition. Missing = `true`.
- `false` = Part A never sends the reminder, dims or locks for that transition.
- Why: the parent's switches exist in the web app, but without these fields the native schedule does not know a transition was switched off. Not in `types.ts` or Kotlin yet.

### 5.10 Slower, gentler `low_blink` — numbers by Menna (2026-11-22), **agreed as provisional numbers by Shaimaa (2026-11-23), pending the A36 check**
- From sim-F (simulation only, not evidence about children): a blink-rate drop needs minutes to be seen at 1 false alarm per hour, so `low_blink` must be slow and gentle, not a fast alarm.
- **Menna's numbers (2026-11-22, PROJECT.md → Decisions):** rolling window 5 min (was 60 s), rate ≤ 0.6 × the child's baseline (unchanged), held 2 min (was 3 s), cooldown 15 min (was 20 s). Display: a 5 s banner «متنساش ترمش 👀» / «متنسيش ترمشي 👀» that does not cover the screen or block touches, + voice clip `low_blink`; no full-screen alert for `low_blink`. Web and Kotlin follow these numbers. **`eyes_tired` (2026-11-23):** own cooldown 15 min, and after its rest the blink-rate window restarts empty (5 fresh minutes needed). **Signed off by Shaimaa 2026-11-23 as provisional numbers:** basis is sim-F (simulation, not this exact rule); nothing tested on the A36; to be checked on the A36 for false alarms in a normal session before the demo.

### 5.11 Alert policy `eyeNudge`, 6-digit PIN, `skipTransition()` — added by Menna (2026-11-28), **agreed by Menna and Shaimaa 2026-12-18, as built in `785fb7c`: `long_stare` / `eyes_tired` = full-screen rest, `low_blink` = banner, `long_stare` 30 s** (replaces the 2026-12-01 hint-only text)
- New event `eyeNudge` (Android: `AlertPolicy.kt`; web mock: `eye/alertPolicy.ts`): what the child should see, decided from the `eyeEvent`s. Shapes: `{action:'hint', signal}` · `{action:'full', signal:'too_close'}` · `{action:'close', signal:'too_close', praise}` · `{action:'break', activity, seconds}`. `eyeEvent` stays as it is (raw measurements); the UI shows alerts from `eyeNudge` only.
- Blink signals: `long_stare` and `eyes_tired` -> full-screen rest; `low_blink` -> banner (hint). `long_stare` fires after 30 s (as built in `785fb7c`, agreed 2026-12-18). Only `too_close` leads to the 2-min break.
- `unlock()` result gains `lockedForMs` (> 0: 5 wrong PINs, wait 1 minute). `setPin()` accepts exactly 6 digits and refuses easy PINs.
- `skipTransition({at})`: skip the one transition already running when the setup ends.
- **too_close timing — agreed (Shaimaa 2026-12-05), as built in `1bf22ee`:** the full screen comes 5 s after Looka's corner line **ends** (`hintLineStarted()` holds the count, `hintLineEnded()` starts the 5 s), at most 15 s after the hint; voice off / error / no clip → 5 s from the hint, as before. Seconds with an unreliable face count for neither timer.
- **Android with LOOKA in front — agreed in principle (Shaimaa 2026-12-05), not built:** there the policy is Kotlin's but the web speaks the line, so the full screen still comes 5 s after the hint. The same timing needs a new plugin method (the web reports the line start / end); its exact CONTRACT text must be shown to Shaimaa before it is implemented.

### 5.12 `eyeBattery` in `eyeState` — added by Menna (2026-11-28), **agreed as provisional numbers (Shaimaa 2026-12-01); dark and low-blink factors not validated**
- New optional field `eyeBattery` (0–100) in every `eyeState`: Looka's eye battery, computed on the phone by `EyeBattery.kt` (web mock: `eye/eyeBattery.ts`, same rules). Empties while the child looks at the screen (normal use: 90 min, Menna 2026-11-28; each alert shown (hint / full / rest) takes 5; x2 closer than 30 cm, x3 closer than 20 cm, +50 % blink rate < 60 % of the child's baseline, +30 % dark); fills during rest / break screens and the lock (2-min break = +50) and while the child is away (empty -> full in 10 min, screen-off time counts). Optional, so a plugin without it still works; the UI then hides the battery.
- Uses the quality guard as it is: `reason:'no_face'` = away (charging); other unreliable reasons = the child is still using the phone (normal drain, no judging).

### 5.13 Long break (`longBreak` nudge, `endLongBreak()`) — added by Menna (2026-11-29), **agreed as provisional rules (Shaimaa 2026-12-01); `stares` depends on validated blink detection**
- New `eyeNudge` shape `{action:'longBreak', reason, seconds}` (Android `LongBreak.kt`, web mock `eye/longBreak.ts`): a 5-minute rest when it went too far. `reason`: `after_break` (battery < 25 within 10 min after a break) · `two_breaks` (2nd break within 30 min; replaces that break) · `close_long` (< 30 cm for 5 min in total within 15 min) · `stares` (3 `long_stare` in 10 min) · `continuous` (90 min without 5 min away). Max 2 a day, none in the 30 min after one; no other alert while it runs. `seconds` = what is left (sent again when LOOKA moves to the front or back).
- No PIN to end it early (Menna 2026-11-29: a child who learns the PIN would skip every break; 5 minutes is short).
- Stage B shadow mode: `minutes_*.csv` in the T0 signal log (wallMs, blinkPerMin, distanceCm, blinkZ, distZ, unusual, history, battery, longBreak). Logged only; nothing is shown to the child.

### 5.14 Monitor every app, parent exceptions (`setExceptions()`, `getInstalledApps()`) — added by Menna (2026-11-30), **agreed (Shaimaa 2026-12-01)**
```ts
setExceptions?(o: { packages: string[] }): Promise<void>;   // optional, like setPin
getInstalledApps?(): Promise<{ label: string; package: string }[] | { apps: { label: string; package: string }[] }>; // Android resolves { apps }
```
- Architecture v2 (PROJECT.md 2026-11-28): LOOKA watches every app by default; the parent picks the exceptions in parent settings (behind the PIN; web card Â«ØªØ·Ø¨ÙŠÙ‚Ø§Øª Ù„ÙˆÙƒØ§ Ù…ØªØ´ØªØºÙ„Ø´ ÙÙŠÙ‡Ø§Â»).
- `getInstalledApps()`: launcher apps on the phone (label + package), LOOKA itself left out, sorted by label.
- `setExceptions({ packages })`: invalid package names are dropped (max 200); saved on the phone only. When the list is not empty and Android's **usage access** is not granted, the parent first reads why (Arabic dialog), then Android's usage-access page opens.
- While an excepted app is in front (read from `UsageStatsManager`, the package in front only), **the eye alerts stay off**: no hint / banner / full screen / rest / break / long break, and an open one closes. **The transition dim and lock are not excepted** (they are the parent's study / sleep rule; otherwise opening an excepted app would skip bedtime). LOOKA's own screens are never excepted. Without usage access, nothing is excepted.
- Nothing leaves the phone; the logcat line says only `excepted app in front=true/false` (no package name).

### 5.15 Alert receipts from the background (`getPendingReceipts()`, `ackReceipts()`) — added by Menna (2026-12-05), **agreed (Shaimaa 2026-12-05)**
```ts
type Receipt = { id: string; t: number; type: 'too_close' | 'low_blink' | 'long_stare' | 'eyes_tired';
  confidence: Confidence; distanceCm: number | null; calibrated: boolean; rate: number | null;
  baseline: number | null; staringSec: number | null };      // same fields and meaning as makeReceipt() (§5.1)
getPendingReceipts?(): Promise<{ receipts: Receipt[] }>;     // optional; does NOT delete
ackReceipts?(o: { ids: string[] }): Promise<void>;            // deletes only these ids
```
- Why: in the foreground the web makes a receipt for each alert event; alerts raised by the native service while LOOKA is in the background never reached the web, so the parent report missed them.
- The service makes one receipt per alert event (the 4 types above) while LOOKA is in the background and no excepted app (§5.14) is in front. No receipt for the long break (its `too_close` events already have one). Numbers only: no frames, no images.
- `id` = `"<type>@<t>"`, the same on both sides: an alert stored by the web and by the native side is kept once. Old web receipts without `id` get the same id from type + t.
- Native store: SharedPreferences JSON, at most 500, the oldest (by `t`) dropped first. Web store (localStorage): also 500, the oldest by `t` dropped first.
- The web calls `getPendingReceipts()` at app start and when LOOKA comes back to the front, saves them in localStorage, then `ackReceipts({ ids })` with the saved ids only. If the app is killed between get and save, the next get returns them again and the merge keeps each id once. Entries that fail the web's check can never become valid: they are acked too (deleted natively); the web logs only their count.

### 5.4 Open questions for Menna
- Names/strings of `confidence`; add `"covered"` to `reason` for monitoring-blocked?
- Sample numbers (30 frames, ≥ 15 usable) and the 20–60 cm range.
- Is calibration per child + phone, and must it be redone when the child changes?
- Should the alert receipt for `too_close` carry `distanceCm` and `confidence`?
- ~~How v0.2 gets approved~~ â†’ rule proposed at the top of this file (2026-11-21, waiting for Menna).

