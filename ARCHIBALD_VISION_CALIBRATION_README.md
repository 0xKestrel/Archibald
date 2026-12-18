# Archibald vision analysis and calibration update

## Included changes

- `Agent/analysis.py`
  - Loads exactly five `frame_*.jpg` images from the Reel's project-local frame directory.
  - Checks every path through `resolve_project_path`, validates JPEG markers, and sends the frames to Ollama as the `images` field on the user message.
  - Loads optional `USER.md` from the project root. If missing or empty, personal relevance is deterministically set to `unknown`.
  - Adds `visual_summary`, `visual_dependence`, `reconstruction_feasibility`, `personal_relevance`, and `personal_relevance_reason` to `ReelAnalysis`.
  - Records frame names/count/bytes and profile availability in analysis performance metadata.
  - Keeps visual evidence separate from unreliable transcript evidence.

- `Agent/calibration.py`
  - Lists saved analyses that have not yet been calibrated.
  - Interactively records corrected categorical and text fields.
  - Supports calibration of older transcript-only analysis JSON files by filling missing vision/profile fields as explicitly unknown in the calibration record only; the old analysis file remains unchanged.\n  - Stores the original AI analysis, corrected fields, per-field agreement, notes, model name, and timestamp in append-only `Processing/Analyses/calibration.jsonl`.
  - Does not edit analysis JSON, transcripts, or original videos.

- `tests/test_analysis.py`
  - Updates fixtures for the expanded schema.
  - Adds schema and frame-loading tests.

## Apply

Extract this ZIP into the root of the existing project:

```powershell
cd D:\Development\Insta_Project
Expand-Archive -Path .\archibald-vision-calibration-update.zip -DestinationPath . -Force
```

This source update does not include your local `Reels`, `Processing`, `Database`, `.venv`, or `USER.md` data. It overlays the source files only.

## Verify

```powershell
.\.venv\Scripts\python.exe -m compileall -q Agent tests
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m Agent.calibration --help
```

## Run one fresh Reel

Choose an inventoried Reel that has not already been analysed and whose video still exists under the project's input folder. Do not reuse a Reel with an existing analysis JSON because Archibald intentionally refuses to overwrite it.

```powershell
.\.venv\Scripts\python.exe -m Agent.process_one YOUR_FRESH_REEL_ID
.\.venv\Scripts\python.exe -m Agent.analysis YOUR_FRESH_REEL_ID
```

The analysis stage requires exactly five previously extracted JPEG frames and a verified transcript. Ollama must be running locally with the configured `qwen3.5:4b` model available.

Inspect the generated JSON at:

`Processing\Analyses\YOUR_FRESH_REEL_ID.json`

Check:

- `performance.frame_count` is 5.
- `performance.frame_files` lists the five images actually sent.
- `performance.user_profile_available` is true.
- The five new schema fields are populated.
- `visual_summary` describes only visible evidence.
- `reconstruction_feasibility` does not claim unseen tutorial steps can be reconstructed.

## Start calibration

```powershell
.\.venv\Scripts\python.exe -m Agent.calibration --list
.\.venv\Scripts\python.exe -m Agent.calibration --next
```

Or review a specific Reel:

```powershell
.\.venv\Scripts\python.exe -m Agent.calibration --review YOUR_REEL_ID
```

Calibration records are appended to `Processing\Analyses\calibration.jsonl`. Existing analysis JSON files and original media are never overwritten or deleted.

## Validation performed for this update

- Python compilation succeeded.
- All 21 analysis and calibration tests passed.
- Calibration CLI help command succeeded.
- A real Ollama vision run has **not** been executed in this build environment because this archive does not include your local videos, processing data, Ollama service, or model runtime. The first fresh Reel run must be performed on your Windows machine.
