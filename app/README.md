# app/
React 19 + Vite + **TypeScript** (strict) + Capacitor. Arabic, RTL. Design tokens and screens follow `docs/DESIGN.md`.

## Run
```bash
cd app
npm install
npm run dev        # http://localhost:5173  (DEV-only eye mock panel: /#/dev/eye)
npm test           # vitest (mock eye engine + plugin mock)
npm run lint       # oxlint
npm run build      # tsc -b && vite build -> dist/
```

## Layout
| Path | What |
|---|---|
| `src/eye/types.ts` | The eye interface from `docs/CONTRACT.md` (`EyeState`, `EyeEvent`, `DailySummary`, `LookaEyePlugin`) |
| `src/eye/engine.ts`, `mockEye.ts` | Mock of the Kotlin plugin: same methods and payloads, synthetic data (not evidence about children) |
| `src/eye/client.ts` | `eye` = mock on the web, the real `LookaEye` plugin on Android |
| `src/eye/useEye.ts` | `useEyeState()`, `useEyeEvents()` |
| `src/screens/` | One file per screen (two people edit here, so keep it that way). `Reader.tsx` and `Calibration.tsx` belong to Shaimaa |
| `src/routes.tsx` | All routes (HashRouter, works inside Capacitor) |
| `src/styles/` | `tokens.css` (from DESIGN.md), `global.css` |
| `../assets/` | Art; served as the Vite `publicDir`, use `asset('looka/wave.png')` |

## Rules for code here
- Imports use the file extension (`'./x.ts'`, `'./Y.tsx'`); no enums or parameter properties (`erasableSyntaxOnly`).
- Never log or store a PIN, a camera frame or a face crop.
- Anything the contract does not define is a mock-only assumption and is marked in the code.

## Parent linking (Firebase)
A parent's own phone links to the child's phone with a 6-digit code; only the schedule (+ its two
switches) and the CONTRACT §4 daily summary go to Firestore. Code: `src/services/` (`linking.ts`,
`linkController.ts`, `firebaseBackend.ts`), rules: `../firestore.rules`, screens: `/parent/link` and
`/parent/remote` (parent phone), «موبايل الأهل» in the parent settings (child phone).
- Config: copy the six `VITE_FIREBASE_*` names from `../.env.example` into `app/.env` (gitignored) with the
  values from Firebase console -> Project settings -> Your apps -> Web. Without them the app builds and
  runs as before and the linking screens say it is not available.
- Rules: Firebase console -> Firestore Database -> Rules -> paste `../firestore.rules` -> Publish
  (or `npx firebase-tools deploy --only firestore:rules --project <id>` after `firebase login`).
- Rules tests (Firestore emulator, needs Java 21+): `npm run test:rules`. Not part of `npm test`.
- Anonymous sign-in must be enabled (Authentication -> Sign-in method -> Anonymous).

## Android
`app/android/` was generated with `npx cap add android` (Capacitor 8, appId `com.looka.app`); the Kotlin eye plugin will live there (Part A).
Gradle wrapper changed from 8.14.3 to **9.5.0**: 8.14.3 cannot run on the JDK 25 bundled with Android Studio, and Gradle ≥ 9.6 removed an API that Capacitor's AGP 8.13 needs. Needs `JAVA_HOME` = Android Studio `jbr`.

Run the real app on an emulator or a phone (USB / wireless adb):
```bash
cd app
npm run build && npx cap sync android   # after changing web code, for an install without the dev server
npx cap run android                     # build + install + open; pick the device from the list
```
Live reload (edit code → the app on the device updates; **not tested yet**): keep `npm run dev -- --host` running in another terminal, then
```bash
npx cap run android --live-reload --host localhost --port 5173 --forwardPorts 5173:5173
```
`--forwardPorts` runs `adb reverse`, so the device reaches the laptop's dev server without Wi-Fi or firewall rules.
Emulator (Android Studio → Device Manager): the AVD needs ≈ 4 GB free RAM and enough free disk for its data partition; close idle Gradle daemons (`android\gradlew --stop`) if it fails with `VirtualAlloc failed`.
