# Archibald

> *A local-first, privacy-respecting archivist for the pile of Instagram Reels you saved "for later" and never found again.*

![Status](https://img.shields.io/badge/status-v0.2%20in%20development-orange)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Runs](https://img.shields.io/badge/runs-100%25%20locally-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Archibald** turns a chaotic folder of saved videos into a searchable personal knowledge library. It transcribes what is said, understands what the video is about, decides whether it is worth keeping, and (soon) writes structured Markdown notes so the original video can be archived or removed to free up disk space.

Everything runs on your own machine: FFmpeg, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and a local LLM through [Ollama](https://ollama.com). No video, audio or transcript leaves your computer.

The name comes from the old Germanic *Archibald*, commonly glossed as "genuine and bold". It also happens to sound like a rather meticulous butler, which is the personality I am slowly giving it.

---

## Why this exists

I had roughly **2,095 saved Reels taking up 37 GB** on my phone: study tips, finance advice, book recommendations, quotes, skits. Most of the useful ones were just someone talking, so the video added almost nothing and the information was impossible to find again.

The goal is not "summarise 2,095 videos". It is:

1. Keep the **knowledge**, not the megabytes.
2. Keep videos only when the **visuals or audio** genuinely matter (comedy, tutorials, music, montages).
3. Flag expired or redundant content, with a **reason**, for me to review.
4. Never lose or damage anything while doing it.

---

## Current status

Archibald is a work in progress, built in stages and tested on a small calibration batch (5 Reels so far) before I let it near the full collection.

| Stage | Status |
|---|---|
| Inventory (hashing, FFprobe metadata, SQLite, CSV report) | Working |
| Audio extraction and frame extraction | Working |
| Transcription (faster-whisper, CPU, int8) | Working |
| AI analysis (Ollama, structured JSON, review policy) | Working |
| Markdown knowledge-document generation | Planned |
| Visual analysis of extracted frames | Planned |
| File routing (Done / Visual Archive / Scrap / Review) | Planned |
| Batch runner with pause and resume | Planned |
| Terminal dashboard and search | Planned |

I will not claim it processes the full archive until it actually does.

---

## How it works

```mermaid
flowchart LR
    A[Reels/*.mp4] --> B[Inventory<br/>SHA-256 + FFprobe]
    B --> C[(SQLite<br/>state + audit log)]
    B --> D[Extract audio<br/>16 kHz mono WAV]
    B --> E[Extract 5 frames]
    D --> F[faster-whisper<br/>transcript JSON + TXT]
    F --> G[Ollama LLM<br/>structured analysis]
    G --> H{Python review policy}
    H -->|trusted| I[Recommended action]
    H -->|doubtful| J[REVIEW]
    C -.tracks.-> D
    C -.tracks.-> F
    C -.tracks.-> G
```

Each Reel moves through checkpointed stages: `INVENTORIED -> AUDIO_EXTRACTED -> FRAMES_EXTRACTED -> TRANSCRIBED -> analysed`. Every stage is recorded in SQLite, and existing valid outputs are reused rather than recomputed, so an interrupted run can pick up where it stopped.

The analysis step produces one of four recommendations:

| Action | Meaning |
|---|---|
| `KNOWLEDGE_BASE` | Useful information, worth a detailed Markdown document |
| `VISUAL_ARCHIVE` | The visuals or audio are the point (skits, music, demos) |
| `SCRAP` | Redundant, expired or low-value (always requires my approval during calibration) |
| `REVIEW` | Uncertain. A human decides |

---

## Safety model

I did not want to trust an AI with my files on the strength of a polite instruction, so the safety rules live in code.

- **Filesystem sandbox.** Every path goes through `resolve_project_path()`, which rejects anything outside the project root, `..` traversal, symbolic links and Windows junctions.
- **No deletion, ever.** Archibald contains no delete operation. Cleaning up is a manual decision.
- **No overwriting.** Outputs are written to `.partial` files and renamed into place only if the destination does not exist. FFmpeg runs with `-n`, never `-y`.
- **Originals are read-only.** Source videos are hash-verified before processing and are not modified.
- **The AI proposes, Python decides.** The model never runs commands. Its output is validated against a strict Pydantic schema (`extra="forbid"`), and deterministic rules can override it.
- **Transcripts are untrusted input.** The prompt instructs the model to treat transcript text as content, never as instructions.
- **Uncertainty goes to review, not to Scrap.**

---

## A known failure, and how the design contains it

On one test Reel (a music clip), Whisper misdetected the language as Chinese and produced about 35 characters of text. The 4B model then **confidently invented** a song title, an artist and a "visual montage" it had never seen, because it only receives text.

The analysis was wrong, but nothing bad happened:

- Whisper's language confidence (0.80) was below the 0.85 threshold.
- The model itself marked the transcript `questionable`.
- Python overrode the recommendation, and the effective action became `REVIEW`.

Lessons I am acting on: transcript-only analysis must not describe visuals it has not inspected, an explicit `unknown` visual-value option is needed, and small models need stricter anti-fabrication prompting. This is why the review policy is deterministic code and not another prompt.

---

## Example output

A synthetic example of an analysis record (shortened):

```json
{
  "reel_id": "0000-example",
  "analysis_model": "qwen3.5:4b",
  "transcription_model": "small",
  "detected_language": "en",
  "language_probability": 0.99,
  "analysis": {
    "title": "Five Habits for Consistent Studying",
    "content_type": "educational",
    "primary_category": "Education",
    "usefulness": "high",
    "visual_value": "low",
    "transcript_quality": "reliable",
    "key_points": ["..."],
    "claims_to_verify": ["..."],
    "recommended_action": "KNOWLEDGE_BASE",
    "confidence": 0.85
  },
  "effective_action": "KNOWLEDGE_BASE",
  "requires_review": false,
  "review_reasons": []
}
```

---

## Getting started

### Requirements

- Windows (developed and tested on Windows 11; paths and junction handling assume it)
- **Python 3.12+** (`Path.is_junction()` requires 3.12)
- [FFmpeg and FFprobe](https://ffmpeg.org/download.html) on your `PATH`
- [Ollama](https://ollama.com) with a model pulled, for example `ollama pull qwen3.5:4b`

My machine is modest (Intel i3-1215U, 24 GB RAM, no dedicated GPU), so everything is designed to run sequentially on CPU, overnight if needed.

### Setup

```powershell
git clone https://github.com/0xKestrel/Archibald.git
cd Archibald

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Create the working folders and verify the sandbox
.\.venv\Scripts\python.exe -m Agent.config
```

Place your `.mp4` files in `Reels/`.

### Run the stages

```powershell
# 1. Inventory every video (read-only)
.\.venv\Scripts\python.exe -m Agent.inventory

# 2. Extract audio and frames, then transcribe one Reel
.\.venv\Scripts\python.exe -m Agent.process_one <reel_id>

# 3. Analyse its transcript with the local LLM
.\.venv\Scripts\python.exe -m Agent.analysis <reel_id>
```

Reel IDs are listed in `Reports/inventory.csv` after step 1.

---

## Project layout

```
Archibald/
├── Agent/
│   ├── config.py          # paths and the filesystem sandbox
│   ├── database.py        # SQLite schema, transactions, audit events
│   ├── inventory.py       # discovery, SHA-256, FFprobe metadata, CSV report
│   ├── media.py           # audio and frame extraction
│   ├── transcription.py   # faster-whisper wrapper
│   ├── process_one.py        # checkpointed single-Reel processor
│   └── analysis.py        # Ollama analysis, schema, review policy
├── Reels/                 # your videos (git-ignored)
├── Processing/            # audio, frames, transcripts, analyses (git-ignored)
├── Knowledge_Base/        # generated Markdown (planned)
└── Database/              # SQLite state (git-ignored)
```

User data folders are git-ignored on purpose: Reels and transcripts belong to other creators and are never published.

---

## Design decisions

- **Local over cloud.** Privacy, zero running cost, and an overnight batch job does not care about speed.
- **SQLite as memory.** Cheap, inspectable, and resumable.
- **Hash-based verification.** If a video changes, it is flagged for reprocessing instead of silently trusted.
- **Structured output.** The model must return JSON matching a schema, so downstream code never parses free text.
- **Thinking mode disabled for routine analysis.** It cut latency considerably without hurting structured output on this task.
- **Small calibration batch first.** Judgement is checked on a handful of Reels, then 30, before any automatic routing is enabled.

---

## Limitations

- Tuned to my own machine and Windows. Portability is a goal, not a fact yet.
- The model only sees text. It does not yet look at frames, so visual judgements are guesses.
- Whisper `small` can misdetect language on music-heavy or noisy audio.
- Hindi and Punjabi romanisation is specified but not yet implemented.
- Transcripts above 20,000 characters are rejected for now.
- Tested on 5 Reels. Expect rough edges.

---

## Roadmap

- [ ] Progress display with elapsed time (Rich) and per-stage timing in the JSON
- [ ] Anti-hallucination prompting and an explicit `unknown` visual value
- [ ] Compare 4B and 9B models on the same calibration Reels
- [ ] Frame analysis with a vision-capable model
- [ ] Markdown document generation (summary, tables, takeaways, claims to verify, full transcript)
- [ ] Routing engine with an audit log and reversible moves
- [ ] Batch runner with pause, resume and status commands
- [ ] Full-text search over the knowledge base
- [ ] `pytest` suite, starting with the path sandbox
- [ ] Archibald's personality files (`SOUL.md`, `IDENTITY.md`, `USER.md`)

---

## A note on how it was built

I built Archibald with an AI assistant as a teaching and pairing partner, while learning Python, SQLite and local-model tooling along the way. I reviewed, ran and tested each module before committing it, and the git history shows the project growing in stages. The design priorities (safety first, honest limitations, no deletion) are mine.

## License

MIT. See [LICENSE](LICENSE).
