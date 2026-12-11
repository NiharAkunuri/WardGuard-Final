# WardGuard — voice-first bedside co-pilot for junior doctors

WardGuard helps a junior doctor on an Indian hospital ward turn a spoken bedside note into a safe, audited clinical record. You speak in English, Hinglish, or (with a Sarvam key) any of 11 Indian languages. WardGuard then:

1. pulls out the vitals and findings,
2. asks for whatever is missing,
3. reads every number back before saving,
4. computes **NEWS2, qSOFA, GCS, Wells DVT and AKI deterministically in Python**,
5. escalates AMBER/RED beds to the senior with an **ISBAR** card, and
6. writes everything to SQLite in a single transaction, with an audit trail.

It covers two ward settings: **Casualty / General** and **Post-Op**. A discharge workflow is planned for a later version.

> Built for Scaler × Wispr Flow "India Runs on Voice", Round 2: Healthcare Access.

**▶ Demo video:** [WardGuard demo on YouTube](https://youtu.be/urdh0dRkUxM) (4 min 42 s)

---

## Run it (zero keys needed)

```bash
docker compose up --build
```

Then open **http://localhost:8000**. The live database dashboard is at **http://localhost:8000/dashboard**, and the interactive API docs are at `/docs`.

- **No `.env` and no API keys are needed.** The top bar shows *"Sarvam Voice API: Key not set (Zero-Key Browser Voice Mode Active)"*, and the browser's own speech recognition and speech synthesis are used.
- The first build installs the Python packages, which takes about a minute. After that the container starts in about 2 seconds: `docker compose up`.
- Run the test suite inside the container:

  ```bash
  docker compose run --rm wardguard pytest -q
  ```

- Stop and wipe the database: `docker compose down -v`. You can also press **↺ Reset Demo** in the app.

Use Chrome or Edge for live mic input; Firefox has no Web Speech recognition. You don't need a mic at all: every scenario has **▶ Simulate Turn** buttons, and you can also type a turn.

## Hands-free mode: "Hey Wardy" (installable phone app)

This repo adds a hands-free mode on top of the original WardGuard. The doctor never touches the phone:

1. Tap **🎧 Hands-free: On** once. The phone now waits for **"Hey Wardy"**.
2. Say **"Hey Wardy"** and wait for the rising chime. Then speak the round, e.g. *"Bed C 14, pulse 104, BP 100 by 60…"*.
   - **Just stop talking when you're done.** A 2-second pause ends the turn (falling chime). There is no word to say.
   - A shorter pause, e.g. to glance at the monitor, doesn't end it.
   - Starting with a bed number switches to that bed first.
3. WardGuard talks back: the read-back, the missing values, or "say confirm".
4. To answer, say **"Hey Wardy"** again, wait for the chime, then the values or "confirm". WardGuard never listens without the wake word.
5. Say "stop listening", or tap the button, to turn it off.

**How it works.** The wake word is detected **on the device and offline**, using [Vosk](https://alphacephei.com/vosk/) compiled to WebAssembly (`vosk-browser`, Apache-2.0) with the small English model.
- "Wardy" isn't in the model's vocabulary, so the recogniser is restricted to how the model hears it ("hey ward he", "hey ward d", "hey wordy"…) plus decoys that soak up look-alikes ("hey buddy", "hey body", "hey worthy", "hey hardy"). Only its final result counts, which is why you pause for the chime.
- Synthetic test, 12 voices including 3 Indian-English voices, decoded at the phone's 48 kHz rate: it fired on **44 of 48** "Hey Wardy" clips and on **0 of 45** other ward phrases (*"Hey buddy"*, *"Hey Ravi"*, *"Call the ward boy"*, *"Pulse forty"*, *"Hey, what are you doing"*…).
- No audio leaves the phone until the wake word is heard.
- The end of a turn is a 2-second silence, measured against a noise floor that adapts to the room. 2 minutes is the hard limit. If you say "done" out of habit, it is dropped from the clinical text.
- After the chime, the round goes through the normal voice path: Sarvam STT when a key is set, otherwise the browser's own speech recognition. Talkback is Sarvam Bulbul or the browser voice, so the Sarvam setup is unchanged.

The engine and model (about 47 MB, checksum-pinned) are downloaded by `scripts/fetch_wakeword.py` during `docker compose up --build`. Outside Docker, run `python scripts/fetch_wakeword.py` once. If the download fails, the app still starts and shows *"Hands-free unavailable"*.

**Install it on a phone.** WardGuard is a PWA, with a manifest, icons and a service worker that caches the app shell and the wake-word model.
- Phone browsers only allow the microphone on **HTTPS** (or `localhost`), so expose the server over HTTPS, for example with `cloudflared tunnel --url http://localhost:8000`.
- Open that URL in Chrome on Android and choose **Add to Home screen**, or **Share → Add to Home Screen** in Safari on iOS.
- The screen is kept awake while hands-free is on. A web app cannot listen with the screen locked; that needs a native wrapper, which is the next step.

## Patient briefing: "Hey Wardy, history of bed P-22"

Before taking readings, ask Wardy who is in the bed. Say **"history of bed C-14"**, **"brief me"**, or just the bed on its own (**"Bed P-22"**). Wardy switches to that bed, reads the history aloud, and records nothing.
- **Post-op beds:** the operation and why it was done, the anaesthetic, the post-op day (counted from the surgery date, so it stays right), days in hospital, blood loss and theatre events, drains and lines, background, allergies, and the last NEWS2 and flags.
- **Casualty beds:** what the patient came in with (e.g. *"wheezing on admission"*), the working diagnosis, background, allergies and the last scores.
- **Watch for:** a teaching note for the operation or condition, read after the history. For example, after a Whipple's pancreatectomy: send drain fluid amylase from day 3; more than 3 times the upper limit of normal serum amylase means a pancreatic fistula (ISGPS 2016); blood in the drain can be a sentinel bleed.
- The same history is on screen in the **📋 Patient history** panel, with a **🔊 Brief me** button. API: `GET /api/beds/{bed_id}/briefing`.
- The briefing is spoken in **English and never machine-translated**, like the teaching pearl. Free-text history, operation and drug names are too easy for a translator to mangle.
- New demo bed **P-08**: Prakash Reddy, 56M, day 4 after a Whipple's pancreaticoduodenectomy, with active cancer on his DVT record.

## Optional: Sarvam AI voice (better Indian-language STT and TTS)

1. Create a key at **dashboard.sarvam.ai → API Keys**.
2. `cp .env.example .env` and set `SARVAM_API_KEY=...`, then run `docker compose up` again.
   Alternatively, paste the key into **⚙ Settings** in the app. It is held in server memory only and is lost on restart.
3. The pill turns green: *Sarvam saaras:v4 + bulbul:v4-flash Active*.

| What changes | Zero-key mode | Sarvam mode |
|---|---|---|
| Speech → text | Browser `webkitSpeechRecognition` (en-IN) | Mic audio is converted to 16 kHz WAV, sent to `POST /api/voice/stt`, then to Sarvam `saaras:v4` with `mode=translate` (any Indian language comes back as English) |
| Talkback voice | Browser `speechSynthesis` | Sarvam `bulbul:v4-flash`. For a non-English language, the talkback is translated with Sarvam Translate first |

The key never reaches the browser. If any Sarvam call fails, the app falls back to the browser voice and the ward round carries on. Every Sarvam endpoint returns HTTP 200 with `{"status":"key_not_set"}` when no key is set.

## Optional: Claude in the loop (helps where the rules can't)

With no key the app is unchanged and the pill shows **Claude: key not set**. Paste an Anthropic key in
⚙ Settings (kept in server memory only) or set `ANTHROPIC_API_KEY`. Default model: Claude Haiku 5.5.

| Helper | What Claude does | What it never does |
|---|---|---|
| Fallback reading | Reads values the regex parser missed ("monitor reads 110 beats"). Every value must quote the words it came from; a value whose quote is not in the sentence is dropped. Rules win on any conflict, the same range checks apply, and the talkback says "AI assisted with pulse" before the read-back. | Save anything: the doctor still confirms |
| Corrections | "Scratch the temperature", "pulse was 108 not 118" | |
| Explain | "Why is P-22 red?" in plain words, from the rule outputs | Compute or change a score or the colour |
| Teaching notes | Drafts a "watch for" note for an operation or condition the library has no note for | Give drug doses (a note with a dose is refused) |

**Privacy gate.** Only de-identified fields are sent: ward type, age band, sex, operation, post-op day, readings,
scores and flags, and the spoken sentence with names, bed IDs, ID-like numbers and dates removed. A last check
refuses to send anything that still contains one. Each AI answer carries an **AI** badge and a
"Sent to Claude" record showing exactly what left the server (all requests: Settings → Sent to Claude log). For
real patient data, use an Anthropic account with zero data retention.

**Teaching-notes library** (`teaching_notes` table, same SQLite file, kept across Reset Demo). Lookup order:
clinician-reviewed note → Claude draft → ask Claude once and save the answer as a draft. Synonyms ("Whipple's")
map to one topic, and notes are keyed by post-op stage (day 0-1, 2-3, 4-7, 8+). Citations such as "ISGPS 2016" live
in a separate sources field: shown on screen, never read aloud. Review, reject or export notes in Settings →
📚 Teaching notes (`GET /api/teaching-notes/export`).

If Claude is slow, refuses or fails, the turn falls back to the rules silently.

### Environment variables (all optional)

| Variable | Default | Purpose |
|---|---|---|
| `SARVAM_API_KEY` | *(empty)* | Turns on Sarvam voice |
| `SARVAM_STT_MODEL` | `saaras:v4` | STT model (falls back to `saaras:v3`) |
| `SARVAM_TTS_MODEL` | `bulbul:v4-flash` | TTS model (falls back to `bulbul:v3`) |
| `SARVAM_TTS_SPEAKER` | *(model default)* | Voice persona |
| `SARVAM_TRANSLATE_MODEL` | `sarvam-translate:v1` | Translation model (falls back to `mayura:v1`) |
| `GEMINI_API_KEY` | *(empty)* | Reported in `/api/config/status` only. **No LLM is used anywhere in scoring.** |
| `ANTHROPIC_API_KEY` | *(empty)* | Turns on the optional Claude helpers (or paste a key in Settings) |
| `CLAUDE_MODEL` | `claude-haiku-5-5` | Claude model; Sonnet 5.5 and Opus 5.5 can be picked in Settings |
| `DATABASE_PATH` | `/app/data/wardguard.db` | SQLite file (kept on a Docker volume) |

---

## The 4 spoken demo scripts

You can read these aloud with the mic, type them, or play them with **▶ Simulate Turn 1 → 2 → 3**.

### Scenario 1: Casualty, Bed C-14 (Ramesh Kumar, 58M, penicillin allergy). Ends RED.
1. *"Bed C-14, BP 92 by 60, pulse 118, temp 102, pet mein guarding aur rigidity hai, skin thandi aur clammy"*
   → WardGuard: *"Bed C-14: I still need respiratory rate, SpO2 with oxygen status and consciousness level."*
2. *"Resp rate 22, sats 96 on room air, patient is alert"*
   → *"Confirming Bed C-14: BP 92 by 60, pulse 118, temp 102 F, RR 22, SpO2 96 on room air, alert, cold clammy skin, guarding and rigidity. NEWS2 is 7, qSOFA 2. Risk RED. Say confirm to escalate and log to HIS."*
3. *"Confirm"* → C-14 jumps to the top of the board with a pulsing RED badge. An ISBAR card appears with pending labs (lactate, cultures, amylase, erect CXR), plus a teaching tip that warns against piperacillin-tazobactam because of the penicillin allergy.

### Scenario 2: Post-Op, Bed P-22 (Kavita Devi, 62F, Day 2 post-laparotomy). Ends RED.
1. *"Bed P-22, left calf 4 cm bigger than the right, tender along the deep veins, pitting oedema, urine output 90 ml in 6 hours, drain output 250 ml"*
2. *"BP 108 by 70, pulse 104, resp rate 20, sats 95 on room air, temp 100, alert"*
   → NEWS2 is only **3**, but there are 3 post-op red flags, so the bed is **RED**: **Wells DVT 4 (HIGH)** (surgery + deep-vein tenderness + calf ≥ 3 cm bigger + pitting oedema), **AKI risk** (90 ml urine in 6 h, under 200) and **high drain output** (250 ml, possible bleeding).
3. *"Confirm"*

### Scenario 3: General medical, Bed C-08 (Suresh Gowda, 67M, pneumonia). Ends AMBER.
1. *"Bed C-08, resp rate 22, sats 94 on 2 litres oxygen, pulse 96"*
2. *"BP 118 by 74, temp 100.2, patient is alert"* → NEWS2 **6** (supplemental oxygen alone adds 2), qSOFA 1, so the bed is **AMBER**: review within 1 hour.
3. *"Confirm"*

### Scenario 4: Post-Op, Bed P-15 (Lakshmi Narayanan, 71F, Day 3 post hip replacement). Stays GREEN.
1. *"Bed P-15, BP 130 by 80, pulse 82, resp rate 16, sats 97 on room air"*
2. *"Temp 98.4, patient is alert, urine output 400 ml in 6 hours, no calf swelling, drain output 40 ml"* → NEWS2 **0**, **GREEN**.
3. *"Confirm"* → logged to HIS with **no escalation**.

A printable pack of all four scenarios, the safety checks and Hindi/Telugu walkthroughs is in [`docs/scenario_pack.html`](docs/scenario_pack.html).

**Temperature is in Fahrenheit**, as charted on Indian wards ("temp 102"). Celsius still works if you say "C" or give a value of 45 or below. Values are stored in Celsius, because NEWS2 bands are defined in Celsius, and read back exactly as spoken. An impossible value gets a specific re-check: *"temp 1014"* → "Did you mean 101.4 Fahrenheit?", and *"temp 38.9 F"* → "If you meant Celsius, say 38.9 C".

**Teaching pearls** are produced by deterministic rules in `clinical_engine.teaching_pearl()`. No LLM is involved, and no patient data leaves the server. They appear only after **Confirm**, when they are also read aloud in English after the confirmation. Untick *Read teaching pearl after confirm* if the patient or family can hear.

**Reply language follows the speaker.** With the top bar on *Auto* (the default), WardGuard replies in the language the doctor last spoke. Sarvam STT reports the language it heard, and typed or Wispr text is recognised by its script. Saying "Confirm" keeps the round's language. Pick a fixed language in the top bar to override this.

**Safety demo:** press **⚠ Misheard vital** (*"sats 9 on room air"*). It is rejected with a spoken re-check, nothing enters `clinical_entries`, and a `VALIDATION_REJECTED` row appears in the audit log and on the dashboard.

---

## How it works

```
Mic ─▶ STT (browser or Sarvam saaras:v4 translate) ─▶ text
   ─▶ POST /api/rounds/turn
        clinical_engine.parse_transcript()   regex/keyword rules, Hinglish-aware, no LLM
        schemas.ClinicalFields               Pydantic range checks  ✗ → spoken re-check + VALIDATION_REJECTED
        missing_fields()                     → one short talkback question
        assess()                             NEWS2 · qSOFA · Wells · AKI · post-op rules · risk tree · pearl
        readback()                           mandatory numeric read-back
   ─▶ "Confirm"  → database.confirm_round()   ONE transaction:
        clinical_entries + escalations (AMBER/RED) + beds.risk_level + his_audit_log(HIS_WRITEBACK)
```

**Risk tree** (`clinical_engine.assess`), evaluated top to bottom:
- RED if NEWS2 ≥ 7
- RED if NEWS2 ≥ 5 together with acute abdomen, cold clammy skin or oliguria
- RED if there are ≥ 2 post-op red flags (Wells HIGH, AKI, drain ≥ 200 ml, NG ≥ 400 ml, fluid imbalance)
- AMBER if NEWS2 is 5–6, any single parameter scores 3, or there is 1 post-op flag
- qSOFA ≥ 2 always raises a sepsis alert, and the bed is at least AMBER
- Otherwise GREEN

**Post-op rules:**
- **AKI flag:** urine output under **200 ml in the last 6 hours** (about 0.5 ml/kg/h at 70 kg). Drain output is not part of it; a drain of 200 ml or more is its own flag (possible bleeding).
- **Wells DVT score** (Wells 2003): ≤ 0 LOW, 1–2 MODERATE, ≥ 3 HIGH. Major surgery within 12 weeks adds 1 on every post-op bed. Each other item is captured by voice:

  | Wells item | Points | Say, for example |
  |---|---|---|
  | Calf ≥ 3 cm bigger than the other side (10 cm below the tibial tuberosity) | +1 | "left calf 4 cm bigger" |
  | Tenderness along the deep veins | +1 | "tender along the deep veins", "calf tenderness" |
  | Entire leg swollen | +1 | "whole left leg swollen" |
  | Pitting oedema in the symptomatic leg | +1 | "pitting oedema" |
  | Collateral superficial (non-varicose) veins | +1 | "collateral veins" |
  | Active cancer | +1 | "known cancer on chemo" |
  | Paralysis, paresis or recent leg plaster | +1 | "leg in plaster" |
  | Bedridden ≥ 3 days (casualty beds) | +1 | "bedridden" |
  | Previous DVT | +1 | "history of DVT" |
  | Alternative diagnosis at least as likely | −2 | "cellulitis more likely" |

  If calf swelling is mentioned but not measured, it scores nothing, and WardGuard asks for both calves to be measured.
- **DVT history on the patient record:** active cancer, previous DVT, paralysis or leg plaster, and bedridden ≥ 3 days are recorded once on the patient card (tap to toggle; `PUT /api/beds/{bed_id}/vte-history`). They count in every Wells score, shown as "(record)", unless a round says otherwise ("no previous DVT"). Demo bed P-15 has a previous DVT on record.

**Data sanctity has two layers.** Pydantic v2 (`app/schemas.py`) enforces the same physiological ranges as the SQLite `CHECK` constraints (`app/database.py`), including `systolic_bp > diastolic_bp`. `PRAGMA foreign_keys = ON` is set on every connection. The tests write corrupt rows straight to SQLite to prove the database layer rejects them on its own.

## Repository layout

```
app/main.py             FastAPI routes, voice proxy, static pages
app/clinical_engine.py  parser, NEWS2/qSOFA/Wells/AKI, risk tree, talkback, ISBAR, pearls, demo scripts
app/schemas.py          Pydantic v2 models + physiological ranges
app/database.py         SQLite schema (CHECK/FK), seed, reset, atomic confirm transaction
app/voice_service.py    Sarvam STT / TTS / Translate with key_not_set handling and model fallbacks
app/static/index.html   ward UI: bed board, voice panel, scores, ISBAR, audit log
app/static/handsfree.js hands-free mode: on-device "Hey WardGuard" wake word, auto end-of-speech, follow-up listening
app/static/sw.js, manifest.webmanifest, icons/   installable phone app (PWA)
scripts/fetch_wakeword.py  downloads the wake-word engine + model (checksum-pinned) at build time
app/static/dashboard.html  live view of all 4 tables with row/cell change highlighting
tests/                  pytest: scoring maths, DB sanctity, zero-key boot, all 4 scenarios
docs/scenario_pack.html printable scenario pack for judges
```

## Limitations (honest notes for judges)
- The parser is rule-based, by design: the same input always gives the same output. It covers common Indian ward phrasing, not every possible sentence. Anything it can't parse is asked for again, never guessed.
- Wells history items are kept on the demo patient record and can be toggled on the patient card. In a hospital they would be pulled from the HIS record. The AKI flag is a bedside early warning (< 200 ml urine in 6 h), not a KDIGO diagnosis, which also needs creatinine and body weight.
- Patient histories for the briefing are demo data seeded with the beds. In a hospital they would come from the HIS admission and operation notes. The "watch for" notes are short teaching prompts, not a care protocol.
- The runtime-key Settings endpoint has no authentication. It is meant for a local demo, not a hospital network.
- "Hey Wardy" uses a general English model restricted to a few sound-alike phrases, so say it clearly and pause for the chime. A wake-word model trained on doctors' own voices would be more accurate in a noisy ward.
- A turn ends on a 2-second pause. In a very noisy ward the pause may not register until the noise floor adapts; the 2-minute limit is the backstop.
- Hands-free needs the screen on, because browsers stop the microphone when the phone locks.
- This is a decision-support prototype, not a certified medical device.
