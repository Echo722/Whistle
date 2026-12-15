---
name: whistle-cli
description: Search and inspect the local 1M+ SFX library (Whistle) via the zero-dependency whistle-cli tool. Use when designing sound effects, finding game/UI/Foley/magic audio assets by Chinese/English semantic query, keyword, or reference audio similarity, splitting multi-take sausage WAVs, measuring transient peaks (peak_src_sec) and musical pitch (midi_note), or exporting lightweight 24kHz audition previews before assembling layers in REAPER with reaper-cli.
---

# Searching & Inspecting SFX Assets via `whistle-cli`

Use `whistle-cli` to search a million-scale local SFX library (SQLite FTS5 + Qwen3-0.6B text tower + CLAP2-Large acoustic tower), extract frame-accurate transient/pitch telemetry, and slice lightweight audition clips for multimodal listening — with **zero idle context overhead** and **strict read-only safety** on source audio drives.

## 1. Health Check & Library Orientation

```sh
# Diagnose library DB, online drives (e.g. F:\Sound Effects), vector coverage & worker state
whistle-cli doctor

# Structured library summary (roots, collections, vector coverage, worker status)
whistle-cli status --json
```

If `doctor` reports an unconfigured DB or missing runtime runner, bind it once:
```sh
whistle-cli configure --dir "D:/Whistle"
```

## 2. Searching Assets (`hybrid` / `semantic` / `keyword` & Multi-Layer Batch)

- **`--mode hybrid` (default)**: Fuses SQLite FTS5 exact/trigram matches with Qwen3 + CLAP2 dual-tower vectors (including acoustic compensation for undescribed SFX).
- **`--mode semantic`**: Pure dual-tower semantic + acoustic texture retrieval.
- **`--mode keyword`**: Instant `< 40 ms` stdlib SQLite FTS5 search (`AND`, `OR`, `NOT`/`-exclude`, `"phrase"`, `*` wildcard) with zero GPU usage.
- Offline drives are excluded by default (`online_only: true`).

```sh
# Single-layer search with duration & exclusion filters
whistle-cli search "清脆气泡弹开 -金属 -混响" --min-dur 0.08 --max-dur 0.8 --limit 10 --json

# Pure UCS / filename keyword lookup (<40ms, zero GPU)
whistle-cli search "MAGSpel bubble -loop" --mode keyword --max-dur 2.0 --limit 15 --json
```

### Multi-Layer Batch Search (Recommended for Composite SFX)
When designing a layered sound effect (e.g. `Click` + `Body` + `Tail`), retrieve all layers in **one** GPU batch pass via `--args-file -` (avoids PowerShell 5.1 inner-quote stripping):

```powershell
@'
{
  "mode": "hybrid",
  "layers": [
    {"layer_id": "click", "query": "短促清脆木块敲击 wood click -混响", "max_dur": 0.25, "limit": 8},
    {"layer_id": "body",  "query": "饱满Q弹水泡破裂 cute bubble pop", "min_dur": 0.10, "max_dur": 0.80, "limit": 8},
    {"layer_id": "tail",  "query": "轻盈魔法星光闪烁 chime sparkle -刺耳", "min_dur": 0.40, "max_dur": 1.80, "limit": 8}
  ]
}
'@ | whistle-cli search --args-file - --json
```

## 3. Finding Variations & Reference Audio Matching (`similar`)

```sh
# Find Round-Robin variations from a library file_id
whistle-cli similar --id 482910 --limit 8 --json

# Find cross-vendor layering candidates (avoid same-pack phase cancellation) + semantic tweak
whistle-cli similar --id 482910 --exclude-same-package --sub-query "更低沉厚实 -人声" --limit 8 --json

# Match an external reference audio clip (e.g. game capture or rendered bounce) against the 1M+ library
whistle-cli similar --path "C:/ref/combo_target.wav" --start 0.35 --end 0.95 --limit 12 --json
```

## 4. Acoustic Anatomy (`inspect`) — Sub-Take Splitting, Transients & Pitch

Commercial SFX files often pack 4–10 variations separated by silence ("sausage WAVs") into one file. **Always run `whistle-cli inspect` on candidate IDs before inserting into REAPER:**

```sh
whistle-cli inspect --ids 482910,192034,88312 --json
```

For each file and each detected `sub_takes[]`, `inspect` returns:
- `src_start_sec`, `src_end_sec`, `span_src_sec`: Exact `[start, end)` bounds in original-file seconds.
- `peak_src_sec` (**primary alignment anchor**): Transient energy peak relative to source `0.0s` (invariant even if you widen `src_start_sec` for pre-roll air!), plus `peak_rel_sec`, `onset_src_sec`, `attack_ms`, and `envelope_type` (`transient` / `whoosh_swell` / `sustained` / `one_shot`).
- `is_tonal`, `pitch_hz`, `pitch_note` (e.g. `"G5"`), `midi_note` (e.g. `79.12`): Compute exact `pitch_semitones = target_midi - midi_note` when tuning tonal layers or building ascending combo progressions (`C5 -> D5 -> E5 -> G5`).
- `centroid_hz` & `band_energy_pct` (`low_lt_200hz`, `mid_200_4khz`, `high_gt_4khz`): Check spectral balance across layers.

## 5. Lightweight Audition Previews (`preview`) for Native Audio Models

Many source files are `96 kHz / 24-bit` or multi-minute recordings. Export compact `24 kHz / Mono / 16-bit` slices for multimodal listening instead of loading huge raw WAVs into context:

```sh
# Slice specific sub-takes ('file_id:start-end' or 'file_id')
whistle-cli preview --items "482910:0.12-0.58,192034:2.40-3.10" --json
```

- Read `previews[].preview_path` ONLY for AI listening/evaluation.
- **CRITICAL GUARDRAIL**: Preview filenames carry `__PREVIEW_24K_DO_NOT_INSERT.wav` (blocked by `reaper-cli`). When inserting into REAPER, **always use `previews[].reaper_item`** (`file_path`, `src_start_sec`, `src_end_sec`, `peak_src_sec`), which points to the original lossless source file!

## 6. End-to-End Sound Design Workflow with `reaper-cli`

1. **Decompose & Batch Search**: Split the target SFX into functional layers (`Whoosh` / `Transient` / `Body` / `Sweetener`) and run one batch `whistle-cli search --args-file - --json`.
2. **Inspect & Audition**:
   - Run `whistle-cli inspect --ids ... --json` to split sausage multi-takes, get `peak_src_sec`, and check `midi_note` / frequency balance.
   - Run `whistle-cli preview --items ... --json` on the top 2–3 sub-takes per layer and listen to `preview_path` to pick clean, cohesive takes.
3. **Frame-Aligned Assembly in REAPER**:
   Pass the chosen `reaper_item` blocks directly into `reaper-cli call insert_audio_items --args-file -`:
   ```powershell
   @'
   {
     "sync_at_sec": 1.0,
     "create_missing_tracks": true,
     "on_negative_pos": "shift_group",
     "items": [
       {
         "file_path": "F:/Sound Effects/Whoosh_01.wav",
         "track_name": "SFX_Whoosh",
         "src_start_sec": 0.05,
         "src_end_sec": 0.72,
         "peak_src_sec": 0.58,
         "gain_db": -4.0,
         "fade_in_sec": 0.03,
         "fade_out_sec": 0.08
       },
       {
         "file_path": "F:/Sound Effects/Pop_Vars.wav",
         "track_name": "SFX_Body",
         "src_start_sec": 1.20,
         "src_end_sec": 1.55,
         "peak_src_sec": 1.214,
         "pitch_semitones": -2.0,
         "gain_db": 0.0,
         "fade_in_sec": 0.002,
         "fade_out_sec": 0.06
       }
     ]
   }
   '@ | reaper-cli call insert_audio_items --args-file -
   ```
   *(Notice `reaper_item` from `whistle-cli preview` drops straight into `items[]` once you add `track_name` and mix parameters!)*
4. **Mix, QC & Self-Critique**: Add track FX (`ReaEQ` / compression) via `reaper-cli`, verify loudness/peaks via `reaper-cli call measure_items_loudness '{"check_silence": true}'`, render a bounce, and listen back to the rendered composite to fine-tune timing or EQ.
