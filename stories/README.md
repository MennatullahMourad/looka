# stories/

Story packages live in **`assets/stories/<id>/`**, because `assets/` is Vite's publicDir, so the app can fetch them. This folder holds the tools.

## Package
```
assets/stories/<id>/
  story.json   # text, questions, eye breaks (format: app/src/lib/storyPackage.ts, checked by parseStory)
  images/      # page-01.jpg ... (optional while the art is not made: placeholderPose shows Looka)
  audio/       # page-01.mp3 ... + manifest.json (made by tools/make_audio_gemini.py)
  CREDITS.md   # author / illustrator / translator / licence / tools used
```
- A new package also goes into `PACKAGE_IDS` in `app/src/lib/storyPackage.ts`, plus a row in `app/src/lib/mockData.ts` (library). A test checks that every folder is listed and that every file named in `story.json` exists.
- `story.json` essentials:
  - `pages[].lines[]` = `{who: narrator|looka|grandma|child, text}`.
  - Optional `question` = `{prompt, options[{label, icon?, tone?}], correct, right, wrong}`. A right answer gives 1 star, once per question.
  - Optional `eyeBreak` = `{kind: close_eyes|look_far, seconds, text}`. A page has a question **or** a break, not both.
  - `source` = `{kind: original|storyweaver|dadd|other, url, license, attribution, credits: [{role, name}]}`.
  - **Narration (Menna 2026-11-23):** the narrator (Lulu) always introduces who speaks before a character's line («لوكا قالت لتيتة:» then Looka's own voice); no character starts talking out of nowhere.
  - **Ending (Menna 2026-11-23):** every story ends with «وتوتة توتة… خلصت الحدوتة!», then «ها يا حلوين، مين منكم …؟» fitting the story, and «أشوفكم في حدوتة جديدة!».
  - **Quotes (Menna 2026-11-23):** whenever someone speaks, name the speaker BEFORE the quote: «باباه قاله: «…»», never a bare quote and never the speaker only after it. Applies to every story (narrated pages read by one voice).
  - **Credits in the app (Menna 2026-11-23):**
    - The reader shows only «تأليف: …» and the source website (button «عن الحكاية» and the last page). LOOKA's own stories say «تأليف: فريق لوكا (منة الله وشيماء ومنة)».
    - `/credits` adds the licence and the `attribution` line ("changed by LOOKA"), which CC BY / BY-SA require.
    - A library story must have an «تأليف» credit and a `url`.
  - `reviewed: false` until a team member has read the text.
- Library stories keep their own heroes, names and events (decision 2026-11-21). We add only Looka's questions and breaks between pages, and say so in CREDITS.md. Use the story **text and pictures** only. Never use the platform's own recordings: StoryWeaver Readalongs and videos are CC BY-NC-ND.

## Audio (Gemini 3.8 Flash TTS, decision 2026-11-22; needs internet → the laptop)
```
pip install google-genai lameenc
# GEMINI_API_KEY in the repo's .env (gitignored) or the environment, never in code
python stories/tools/make_audio_gemini.py story assets/stories/looka-origin --only 1,2   # try 2 pages first
python stories/tools/make_audio_gemini.py story assets/stories/looka-origin              # the rest
python stories/tools/make_audio_gemini.py voice assets/voice/lines.json                  # Looka's spoken alerts
```
- **Cast:** `CAST` at the top of the script: narrator Cleo, Looka Nika, grandma Sulafat (prebuilt, free). Each speaker has a style text.
- **How it works:** each line is made alone in its speaker's voice; the lines of a page are joined with a 0.45 s gap and saved as MP3. Girl lines get `page-NN-girl.mp3`.
- **Free quota:** a 429 stops the run cleanly, and the same command continues the next day. Existing files are kept unless you pass `--force`.
- **A new story:** its `story.json` only needs `who` on every line. A new character = a new entry in `CAST`, with a prebuilt voice + a style.
- Listen to every file before committing.
- Tests: `python -m pytest stories/tools`.
