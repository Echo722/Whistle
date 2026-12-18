---
name: whistle-cli
description: Search, acoustically screen, and audition the local 1M+ SFX library (Whistle) via the zero-dependency whistle-cli tool. Use when designing sound effects, finding game/UI/Foley/magic audio assets by Chinese/English semantic query, keyword, or reference audio similarity, filtering by acoustic texture (unpitched vs tonal, attack speed, decay, spectral balance), matching sub-takes inside multi-take sausage WAVs, measuring transient peaks (peak_src_sec) and musical pitch (midi_note), generating BS.1770 K-weighted loudness-matched audition strips (`audition`), or assembling frame-accurate layers in REAPER with reaper-cli.
---

# Searching, Screening & Auditioning SFX Assets via `whistle-cli`

Use `whistle-cli` to search a million-scale local SFX library (SQLite FTS5 + Qwen3-0.6B text tower + CLAP2-Large acoustic tower), screen candidates by physical acoustic qualities, extract frame-accurate transient/pitch telemetry, and build loudness-matched audition strips — with **zero idle context overhead** and **strict read-only safety** on source audio drives.

## 1. Health Check & Library Orientation

```sh
# Diagnose library DB, online drives (e.g. F:\Sound Effects), vector coverage & worker state
whistle-cli doctor

# Structured library summary (roots, collections, vector coverage, worker status)
whistle-cli status --json
```

If `doctor` reports an unconfigured DB or missing runtime runner, bind it once (or run `whistle-cli setup --dir "D:/Whistle"` to bind PATH + Skills together):
```sh
whistle-cli configure --dir "D:/Whistle"
```

> **Tip**: Check `roots[]` in `status --json`. If a previous project export folder is mounted as a root (e.g. `id=5`), pass `--exclude-roots 5` (or `--root 4`) so you retrieve raw library source SFX rather than past rendered bounces.

## 2. Searching Assets (`hybrid` / `semantic` / `keyword`, Acoustic Screening & Sub-Takes)

- **`--mode hybrid` (default)**: Fuses BM25+diversified SQLite FTS5 exact/trigram matches with Qwen3 + CLAP2 dual-tower vectors (including acoustic compensation for undescribed SFX).
- **`--mode semantic`**: Pure dual-tower semantic + acoustic texture retrieval.
- **`--mode keyword`**: Instant `< 60 ms` stdlib SQLite FTS5 search (`AND`, `OR`, `NOT`/`-exclude`, `"phrase"`, `*` wildcard, or exact absolute file/folder paths) with cross-package BM25 diversification by default (pass `--sort filename` for literal filename order).
- Offline drives are excluded by default (`online_only: true`).

### Acoustic Texture Screening, Diversity & Sub-Take Matching
- `--tonality {low,unpitched,medium,high,tonal}`: `--tonality low` rejects pitched melodies AND polyphonic synth/chime tails (`has_tonal_tail`).
- `--attack {sharp,fast,medium,slow}` / `--envelope {transient,one_shot,whoosh_swell,sustained}` / `--decay {short,medium,long}`
- `--low-energy {low,medium,high}` (`< 200 Hz` weight) / `--texture {noisy,bright,balanced,smooth,dark}` (`> 4 kHz` crispness & spectral flatness)
- `--match-subtake`: Evaluates `--min-dur` / `--max-dur` against **individual sub-takes** inside long multi-take sausage WAVs and directly attaches `matched_sub_take` + `reaper_item`.
- `--max-per-package 2 --diversity high`: Caps same-pack clustering and applies CLAP2 acoustic MMR deduplication.
- `--exclude-ids "482910,192034:0.12-0.58"`: Excludes rejected whole files OR specific rejected sub-take slices (keeping other clean takes in file `192034` eligible!).

```sh
# Non-musical fire/magic explosion with fast attack, crisp texture & cross-pack diversity
whistle-cli search "magical fire explosion -music" \
  --tonality low --attack fast --texture noisy --diversity high --limit 10 --json

# Find 0.15s–0.55s lightning hits even inside 20s+ multi-take sausage WAVs (returns reaper_item!)
whistle-cli search "sharp electric lightning crack" \
  --min-dur 0.15 --max-dur 0.55 --match-subtake --max-per-package 2 --limit 10 --json
```

### Multi-Layer Batch Search (Recommended for Composite SFX)
Retrieve all layers in **one** GPU batch pass via `--args-file -` (each layer in `layers[]` must provide its own `query`; top-level and layer-level `exclude_ids` / `exclude_roots` are automatically union-merged):

```powershell
@'
{
  "cue_id": "arcane_impact",
  "mode": "hybrid",
  "max_per_package": 2,
  "exclude_ids": ["482910"],
  "layers": [
    {"layer_id": "click", "query": "短促清脆木块敲击 wood click -混响", "max_dur": 0.25, "match_subtake": true, "attack": "sharp", "limit": 8},
    {"layer_id": "body",  "query": "饱满火焰爆燃冲击 magical fire explosion", "tonality": "low", "low_energy": "high", "limit": 8},
    {"layer_id": "tail",  "query": "轻盈魔法星光闪烁 chime sparkle -刺耳", "min_dur": 0.40, "max_dur": 1.80, "limit": 8}
  ]
}
'@ | whistle-cli search --args-file - --json
```

## 3. Loudness-Matched Batch Audition Strips (`audition` — Recommended!)

Do **not** blindly pick only top 1–3 hits or compare un-normalized clips (loud mastered packs bias listening against dynamic 24-bit raw recordings). Use `whistle-cli audition` to assemble **8–12 candidates per layer into a single ITU-R BS.1770 K-weighted short-block gated (`-18 dB`) `24 kHz` audition strip**:

```powershell
@'
{
  "cue_id": "arcane_impact",
  "diversity": "high",
  "exclude_ids": ["482910", "192034:0.10-0.55"],
  "layers": [
    {"layer_id": "electricity", "query": "lightning impact hit crack", "tonality": "low", "attack": "fast", "limit": 8},
    {"layer_id": "body",        "query": "heavy fire sub boom impact", "tonality": "low", "low_energy": "high", "limit": 8}
  ]
}
'@ | whistle-cli audition --args-file - --json
```

Or audition an explicit candidate list:
```sh
whistle-cli audition --items "482910,192034:0.85-1.30,88312" --layer-id electricity --json
```

Each strip in `strips[]` returns `audition_path` (loudness gain applied **only** to the audition WAV) and numbered `slots[]` with `[strip_start_sec, strip_end_sec]`, `audition_gain_db`, `acoustic` telemetry, and untouched full-range **`reaper_item`**.

## 4. Finding Variations & Reference Audio Matching (`similar`)

```sh
# Find Round-Robin variations from a library file_id
whistle-cli similar --id 482910 --limit 8 --json

# Cross-vendor layering candidates (avoid same-pack phase cancellation) + semantic & acoustic filter
whistle-cli similar --id 482910 --exclude-same-package --sub-query "更低沉厚实 -人声" \
  --tonality low --max-per-package 2 --limit 8 --json

# Match an external reference audio clip (e.g. game capture or rendered bounce) against the 1M+ library
whistle-cli similar --path "C:/ref/combo_target.wav" --start 0.35 --end 0.95 --limit 12 --json
```

## 5. Acoustic Anatomy (`inspect`) & Single Slice Previews (`preview`)

Commercial SFX files often pack 4–10 variations separated by silence ("sausage WAVs"). Run `inspect` (or use `audition` / `--with-reaper-item`) to get exact sub-take coordinates:

```sh
whistle-cli inspect --ids 482910,192034,88312 --json
whistle-cli preview --items "482910:0.12-0.58,192034:0.00-12.00" --strict --json
```

For each detected `sub_takes[]`, `inspect` returns:
- `src_start_sec`, `src_end_sec`, `span_src_sec`: Exact `[start, end)` bounds in original-file seconds.
- `peak_src_sec` (**primary alignment anchor**): Transient energy peak relative to source `0.0s` (invariant even if you widen `src_start_sec` for pre-roll air!), plus `peak_rel_sec`, `onset_src_sec`, `attack_ms`, `envelope_type` (`transient` / `whoosh_swell` / `sustained` / `one_shot`), and `decay_type` (`short` / `medium` / `long_tail` / `sustained`).
- `is_tonal`, `tonality_score`, `has_tonal_tail`, `pitch_source` (`"attack"` | `"tail"` | `null`), `pitch_hz`, `pitch_note` (e.g. `"G5"`), `midi_note` (e.g. `79.12`): Compute exact **`pitch_semitones = target_midi - midi_note`** when tuning tonal layers or building ascending combo progressions (`C5 -> D5 -> E5 -> G5`; check `pitch_source == "attack"` so a tail-only chime note isn't mistaken for the transient fundamental).
- `centroid_hz`, `spectral_flatness`, & `band_energy_pct` (`low_lt_200hz`, `mid_200_4khz`, `high_gt_4khz`): Check spectral balance across layers.
- **CRITICAL GUARDRAIL**: Preview/audition filenames carry `__PREVIEW_24K_DO_NOT_INSERT.wav` (blocked by `reaper-cli`). Note that `preview_window` is capped at `8.0s` by default, while **`reaper_item` always preserves the full un-truncated `source_window`**. Always insert `reaper_item` (`file_path`, `src_start_sec`, `src_end_sec`, `peak_src_sec`) into REAPER — NEVER `preview_path` or `audition_path`!

## 6. End-to-End Sound Design Workflow with `reaper-cli`

1. **Decompose & Batch Audition**: Split the target SFX into functional layers (`Whoosh` / `Transient` / `Body` / `Sweetener`), run `whistle-cli audition --args-file - --json` (8–10 diverse candidates per layer), and listen to each layer's single `audition_path` strip at equal loudness.
2. **Record Picks & Rejects**: Track chosen `slots[].reaper_item`, `file_id`, design role, and rejected IDs/slices (`id:start-end`) in a project manifest; feed rejected IDs/slices into `--exclude-ids` on rework rounds.
3. **Frame-Aligned Assembly in REAPER**: Pass chosen `reaper_item` blocks directly into `reaper-cli call insert_audio_items --args-file -`:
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
   *(Notice `reaper_item` from `audition` / `preview` / `search --with-reaper-item` drops straight into `items[]` once you add `track_name` and mix parameters!)*
4. **Mix, QC & Self-Critique**: Add track FX (`ReaEQ` / compression) via `reaper-cli`, verify loudness/peaks via `reaper-cli call measure_items_loudness '{"check_silence": true}'`, render a bounce, and listen back to verify layer cohesion.
