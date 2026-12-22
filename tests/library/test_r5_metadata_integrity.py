"""Comprehensive Phase 2 behavioral regression tests for R5 metadata integrity & batch rename."""

from __future__ import annotations

import json
import os
import stat
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from mutagen.aiff import AIFF
from mutagen.flac import FLAC
from mutagen.id3 import COMM, ID3, TIT2, TXXX

import audiosearch.library.batch_rename as rename_mod
import audiosearch.library.metadata_writer as writer_mod
from audiosearch.catalog.embedded import (
    BEXT_FIXED_BYTES,
    Coverage,
    EmbeddedStatus,
    read_embedded_metadata,
)
from audiosearch.library.batch_rename import (
    build_rename_preview,
    execute_batch_rename,
    sanitize_filename_stem,
    undo_rename_batch,
)
from audiosearch.library.metadata_fields import extract_canonical_from_raw
from audiosearch.library.metadata_writer import (
    _build_bext_body,
    _build_ixml_body,
    _read_wav_managed_chunks,
    _write_wav_chunks_atomic,
    build_write_back_preview,
    compute_audio_hash,
    execute_write_back,
    hash_mp3_audio_frames,
    hash_ogg_audio_packets,
    hash_wav_data_chunk,
    undo_write_batch,
)
from audiosearch.library.scanner import LibraryScanner, _read_non_wav_tags
from audiosearch.library.store import LibraryStore
from audiosearch.library.ucs import lookup_cat_id


def _chunk(cid: bytes, body: bytes) -> bytes:
    pad = b"\x00" if (len(body) & 1) else b""
    return cid + struct.pack("<I", len(body)) + body + pad


def _build_bext_raw(
    *,
    description: str = "",
    originator: str = "",
    originator_ref: str = "",
    orig_date: bytes = b"",
    orig_time: bytes = b"",
    time_ref: int = 0,
    version: int = 1,
    umid: bytes = b"",
    coding_history: bytes = b"",
    fixed_bytes: int = BEXT_FIXED_BYTES,
) -> bytes:
    buf = bytearray(max(BEXT_FIXED_BYTES, fixed_bytes))
    buf[0:256] = description.encode("utf-8")[:256].ljust(256, b"\x00")
    buf[256:288] = originator.encode("utf-8")[:32].ljust(32, b"\x00")
    buf[288:320] = originator_ref.encode("utf-8")[:32].ljust(32, b"\x00")
    buf[320:330] = orig_date[:10].ljust(10, b"\x00")
    buf[330:338] = orig_time[:8].ljust(8, b"\x00")
    struct.pack_into("<Q", buf, 338, time_ref)
    struct.pack_into("<H", buf, 346, version)
    buf[348:412] = umid[:64].ljust(64, b"\x00")
    if fixed_bytes < BEXT_FIXED_BYTES:
        return bytes(buf[:fixed_bytes])
    return bytes(buf[:BEXT_FIXED_BYTES]) + coding_history


def _make_wav(
    path: Path,
    *,
    freq: float = 440.0,
    before_data: tuple[bytes, ...] = (),
    after_data: tuple[bytes, ...] = (),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    n_samples = 1600
    pcm = (np.sin(2 * np.pi * freq * np.arange(n_samples) / sr) * 12000).astype("<i2").tobytes()
    fmt_body = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    payload = (
        b"WAVE"
        + _chunk(b"fmt ", fmt_body)
        + b"".join(before_data)
        + _chunk(b"data", pcm)
        + b"".join(after_data)
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(payload)) + payload)
    return path


def _make_mp3_frames(n_frames: int = 6, *, last_frame_tail_128: bytes | None = None) -> bytes:
    frame_hdr = b"\xff\xfb\x90\x00"  # MPEG-1 Layer III 128kbps 44.1kHz mono -> 417B
    frame = frame_hdr + (b"\x00" * (417 - len(frame_hdr)))
    if last_frame_tail_128 is None:
        return frame * n_frames
    assert len(last_frame_tail_128) == 128
    last_frame = frame_hdr + (b"\x11" * (417 - len(frame_hdr) - 128)) + last_frame_tail_128
    return (frame * (n_frames - 1)) + last_frame


def _make_id3v1_footer(
    *,
    title: str = "OldV1Title",
    artist: str = "OldV1Artist",
    album: str = "OldV1Album",
    year: str = "2024",
    comment: str = "OldV1Comment",
    genre: int = 12,
) -> bytes:
    return (
        b"TAG"
        + title.encode("latin-1")[:30].ljust(30, b"\x00")
        + artist.encode("latin-1")[:30].ljust(30, b"\x00")
        + album.encode("latin-1")[:30].ljust(30, b"\x00")
        + year.encode("ascii")[:4].ljust(4, b"\x00")
        + comment.encode("latin-1")[:30].ljust(30, b"\x00")
        + bytes([genre])
    )


def _make_aiff(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    samples = (0.3 * np.sin(2 * np.pi * 330.0 * np.arange(1600) / sr)).astype(np.float32)
    sf.write(str(path), samples, sr, format="AIFF")
    return path


def _make_ogg_page(
    *,
    serial: int,
    seq: int,
    header_type: int,
    packets: list[bytes],
) -> bytes:
    seg_table = bytearray()
    payload = bytearray()
    for pkt in packets:
        rem = pkt
        while len(rem) >= 255:
            seg_table.append(255)
            payload.extend(rem[:255])
            rem = rem[255:]
        seg_table.append(len(rem))
        payload.extend(rem)
    header = (
        b"OggS"
        + bytes([0, header_type])
        + struct.pack("<QIII", 0, serial, seq, 0)
        + bytes([len(seg_table)])
    )
    return header + bytes(seg_table) + bytes(payload)


def _walk_riff_cids(path: Path) -> list[tuple[bytes, bytes]]:
    raw = path.read_bytes()
    pos = 12
    out: list[tuple[bytes, bytes]] = []
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        sz = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        out.append((cid, raw[pos + 8 : pos + 8 + sz]))
        pos = pos + 8 + sz + (sz & 1)
    return out


# --- 1. R2-META-1 / META-10 / META-24 / META-25
def test_bwf_bext_unique_sources_multitrack_ixml_short_bext_and_ucs_drone(tmp_path: Path):
    sfx = tmp_path / "sfx"
    umid = bytes.fromhex("060a2b340101010501010d2013000000" + "ab" * 48)
    bext_raw = _build_bext_raw(
        description="Heavy Metal Door Slam",
        originator="BoomStudio",
        originator_ref="REF-99",
        orig_date=b"2025-05-01",
        orig_time=b"14:22:33",
        time_ref=48000,
        version=1,
        umid=umid,
        coding_history=b"A=PCM,F=16000,W=16,M=mono\r\n",
    )
    ixml_xml = (
        b"<BWFXML><IXML_VERSION>1.50</IXML_VERSION>"
        b"<TRACK_LIST><TRACK><NAME>Boom L</NAME></TRACK>"
        b"<TRACK><NAME>Boom R</NAME></TRACK></TRACK_LIST></BWFXML>"
    )
    wav_path = _make_wav(
        sfx / "door_slam.wav",
        before_data=(_chunk(b"bext", bext_raw),),
        after_data=(_chunk(b"iXML", ixml_xml),),
    )
    pre_hash = hash_wav_data_chunk(wav_path)

    db_path = tmp_path / "bwf.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        rec = store.query_page(offset=0, limit=10)[0]

        # All 9 bext fields & both iXML tracks are stored under unique keys without collision.
        fields_map = {k: v for k, v, _src in store.get_metadata_fields(rec.id)}
        assert fields_map["embedded:bext:Description"] == "Heavy Metal Door Slam"
        assert fields_map["embedded:bext:Originator"] == "BoomStudio"
        assert fields_map["embedded:bext:OriginatorReference"] == "REF-99"
        assert fields_map["embedded:bext:OriginationDate"] == "2025-05-01"
        assert fields_map["embedded:bext:OriginationTime"] == "14:22:33"
        assert fields_map["embedded:bext:TimeReference"] == "48000"
        assert fields_map["embedded:bext:Version"] == "1"
        assert fields_map["embedded:bext:UMID"] == umid.hex()
        assert "A=PCM" in fields_map["embedded:bext:CodingHistory"]
        assert fields_map["embedded:ixml:TRACK:1"] == "Boom L"
        assert fields_map["embedded:ixml:TRACK:2"] == "Boom R"

        bext_dict = json.loads(rec.bext_json)
        assert bext_dict["description"] == "Heavy Metal Door Slam"
        assert bext_dict["bext_version"] == "1"
        assert bext_dict["bext_umid"] == umid.hex()

        # Editing only `notes` & writing back preserves disk bext.Description, Version, and UMID.
        store.update_file_metadata(rec.id, {"notes": "Layer 1"})
        res = execute_write_back(store)
        assert res.status == "committed"
        assert hash_wav_data_chunk(wav_path) == pre_hash

        em = read_embedded_metadata(wav_path)
        assert em.status is EmbeddedStatus.OK
        by_src = {v.source: v.value for v in em.values}
        assert by_src["embedded:bext:Description"] == "Heavy Metal Door Slam"
        assert by_src["embedded:bext:Originator"] == "BoomStudio"
        assert by_src["embedded:bext:Version"] == "1"
        assert by_src["embedded:bext:UMID"] == umid.hex()
        assert by_src["embedded:ixml:USER:NOTES"] == "Layer 1"
        assert by_src["embedded:ixml:TRACK:1"] == "Boom L"
        assert by_src["embedded:ixml:TRACK:2"] == "Boom R"

        # R2-META-10: no duplicated canonical `source='embedded'` rows after write-back.
        after_rows = store.get_metadata_field_rows(rec.id)
        assert not [r for r in after_rows if r[0] == "notes" and r[2] == "embedded"]
        assert not [r for r in after_rows if r[0] == "description" and r[2] == "embedded"]
    finally:
        store.close()

    # META-24: truncated bext (<602B) downgrades status & coverage to PARTIAL.
    short_bext = _build_bext_raw(
        description="ShortHead",
        orig_date=b"2024-03-02",
        time_ref=12345,
        version=2,
        umid=umid,
        fixed_bytes=420,
    )
    short_wav = _make_wav(sfx / "short_bext.wav", before_data=(_chunk(b"bext", short_bext),))
    short_meta = read_embedded_metadata(short_wav)
    assert short_meta.status is EmbeddedStatus.PARTIAL
    assert short_meta.family_coverage("bext") is Coverage.PARTIAL

    # META-10: preserve <602B fixed offsets, drop cross-field fallbacks, return None if empty.
    rebuilt = _build_bext_body(short_bext, {"description": "", "fx_name": "ShouldNotLeak"})
    assert rebuilt is not None and len(rebuilt) == BEXT_FIXED_BYTES
    assert rebuilt[0:256].rstrip(b"\x00") == b""
    assert rebuilt[320:330] == b"2024-03-02"
    assert struct.unpack("<Q", rebuilt[338:346])[0] == 12345
    assert struct.unpack("<H", rebuilt[346:348])[0] == 2
    assert rebuilt[348:412] == umid
    assert _build_bext_body(None, {"fx_name": "OnlyFx", "library": "DirPack"}) is None

    # META-25: UCS v8.2 DSGNDrone lookup works.
    drone = lookup_cat_id("DSGNDrone")
    assert drone is not None
    assert drone.cat_id == "DSGNDrone"
    assert drone.category == "DESIGNED"
    assert drone.subcategory == "DRONE"


# --- 2. Legacy 1.13M DB + R2-META-3 + META-11
def test_legacy_polluted_bext_db_disk_baseline_discard_and_no_derived_writeback(tmp_path: Path):
    sfx = tmp_path / "sfx"
    umid = bytes.fromhex("060a2b34" + "11" * 60)
    bext_raw = _build_bext_raw(
        description="Heavy Metal Door Slam",
        version=1,
        umid=umid,
    )
    wav_a = _make_wav(sfx / "MySoundPack" / "door_a.wav", before_data=(_chunk(b"bext", bext_raw),))
    _make_wav(sfx / "MySoundPack" / "door_b.wav", before_data=(_chunk(b"bext", bext_raw),))
    wav_c = _make_wav(sfx / "MySoundPack" / "door_c.wav", before_data=(_chunk(b"bext", bext_raw),))
    wav_plain = _make_wav(sfx / "MySoundPack" / "plain_offline.wav")
    hash_a = hash_wav_data_chunk(wav_a)

    db_path = tmp_path / "legacy_113m.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
        id_a = recs["door_a.wav"].id
        id_b = recs["door_b.wav"].id
        id_c = recs["door_c.wav"].id
        id_plain = recs["plain_offline.wav"].id

        # Simulate legacy 1.13M polluted DB without rescanning: inject ('embedded:bext', '1').
        conn = store._conn()
        with conn:
            for fid in (id_a, id_b, id_c):
                conn.execute(
                    "DELETE FROM metadata_fields "
                    "WHERE file_id = ? AND field LIKE 'embedded:bext:%'",
                    (fid,),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO metadata_fields("
                    "file_id, field, value, source, dirty, updated_at) "
                    "VALUES (?, 'embedded:bext', '1', 'embedded', 0, ?)",
                    (fid, time.time()),
                )

        # Read-only display ignores polluted '1' and preserves files.description fallback.
        canon_ro = store.get_canonical_metadata(id_a)
        assert canon_ro["description"][0] == "Heavy Metal Door Slam"
        assert canon_ro["library"] == ("MySoundPack", "derived", False)

        # Edit ONLY `notes` on legacy BWF: files.description, FTS5, and derived library stay intact!
        store.update_file_metadata(id_a, {"notes": "ok"})
        assert store.get_file(id_a).description == "Heavy Metal Door Slam"
        assert store.query_count(query="Heavy Metal") == 3
        canon_after_note = store.get_canonical_metadata(id_a)
        assert canon_after_note["description"][0] == "Heavy Metal Door Slam"
        assert canon_after_note["library"] == ("MySoundPack", "derived", False)

        # Offline legacy BWF: editing only `notes` then discarding offline keeps description & FTS5.
        store.update_file_metadata(id_c, {"notes": "temp offline note"})
        wav_c.unlink()
        assert store.discard_dirty_metadata([id_c]) == 1
        assert store.get_file(id_c).description == "Heavy Metal Door Slam"
        assert store.query_count(query="Heavy Metal") == 3

        # Write-back uses true disk baseline, keeps bext.Description intact,
        # and NEVER writes derived folder name "MySoundPack" into audio chunks (META-11).
        preview = build_write_back_preview(store, [id_a])
        assert len(preview.items) == 1
        assert preview.items[0].target_values["description"] == "Heavy Metal Door Slam"
        assert preview.items[0].target_values["library"] == ""

        res = execute_write_back(store, [id_a])
        assert res.status == "committed"
        assert hash_wav_data_chunk(wav_a) == hash_a

        em_a = read_embedded_metadata(wav_a)
        by_src_a = {v.source: v.value for v in em_a.values}
        assert by_src_a["embedded:bext:Description"] == "Heavy Metal Door Slam"
        assert by_src_a["embedded:ixml:USER:NOTES"] == "ok"
        assert "embedded:info:ISRC" not in by_src_a
        assert "embedded:ixml:PROJECT" not in by_src_a
        assert "embedded:ixml:USER:LIBRARY" not in by_src_a
        assert "embedded:bext:Originator" not in by_src_a

        # Online discard_dirty_metadata rebuilds disk truth & bumps index_version (LIB-17).
        store.update_file_metadata(id_b, {"description": "TempWrong", "library": "TempLib"})
        ver_before = store.index_version
        cleared_clean = store.discard_dirty_metadata([id_a])
        assert cleared_clean == 0
        cleared = store.discard_dirty_metadata([id_b, id_a])
        assert cleared == 1
        assert store.index_version > ver_before
        rec_b_after = store.get_file(id_b)
        assert rec_b_after is not None
        assert rec_b_after.description == "Heavy Metal Door Slam"
        assert rec_b_after.package == "MySoundPack"
        assert store.get_canonical_metadata(id_b)["description"][0] == "Heavy Metal Door Slam"

        # Offline discard_dirty_metadata never resurrects dirty summary columns (R2-META-3).
        store.update_file_metadata(id_plain, {"description": "TempGhost", "library": "GhostLib"})
        assert store.query_count(query="TempGhost") == 1
        wav_plain.unlink()
        assert store.discard_dirty_metadata([id_plain]) == 1
        rec_plain_after = store.get_file(id_plain)
        assert rec_plain_after is not None
        assert rec_plain_after.description == ""
        assert rec_plain_after.package == "MySoundPack"
        assert store.query_count(query="TempGhost") == 0

        # META-11: ICMT/NOTE do not leak into keywords; ISBJ maps only to subcategory.
        raw_check = [
            ("embedded:info:ICMT", "A comment", "embedded", 0),
            ("embedded:ixml:NOTE", "A note", "embedded", 0),
            ("embedded:info:ISBJ", "SUBCAT_ONLY", "embedded", 0),
        ]
        canon_map = extract_canonical_from_raw(None, raw_check, allow_record_fallback=False)
        assert canon_map["keywords"][0] == ""
        assert canon_map["subcategory"][0] == "SUBCAT_ONLY"
        assert canon_map["description"][0] == "A comment"
        canon_isbj_only = extract_canonical_from_raw(
            None,
            [("embedded:info:ISBJ", "SUBCAT_ONLY", "embedded", 0)],
            allow_record_fallback=False,
        )
        assert canon_isbj_only["description"][0] == ""
        assert canon_isbj_only["subcategory"][0] == "SUBCAT_ONLY"
    finally:
        store.close()


# --- 3. META-9 [P0]: MP3 audio tail starting with b"TAG"
def test_mp3_without_id3v1_but_tag_in_last_128_audio_bytes_never_corrupted(tmp_path: Path):
    sfx = tmp_path / "mp3_tail"
    sfx.mkdir(parents=True)
    audio_tail_128 = b"TAG" + b"REAL_AUDIO_STREAM_BYTES_DO_NOT_TOUCH".ljust(125, b"\x5a")
    mp3_path = sfx / "tag_in_audio.mp3"
    orig_bytes = _make_mp3_frames(6, last_frame_tail_128=audio_tail_128)
    mp3_path.write_bytes(orig_bytes)

    pre_hash = hash_mp3_audio_frames(mp3_path)

    # Verify hash_mp3_audio_frames actually covers the last 128 bytes (no blind b"TAG" strip).
    mutated = tmp_path / "mutated.mp3"
    mutated.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    assert hash_mp3_audio_frames(mutated) != pre_hash

    # Scanner must not hallucinate fake ID3v1 tags out of real audio bytes.
    assert _read_non_wav_tags(mp3_path) == ("", "", [])

    db_path = tmp_path / "mp3_guard.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        rec = store.query_page(offset=0, limit=10)[0]
        store.update_file_metadata(rec.id, {"fx_name": "OverwrittenTitle", "notes": "Safe"})

        res = execute_write_back(store)
        assert res.status == "committed"
        assert res.succeeded[0].audio_sha256_before == pre_hash
        assert res.succeeded[0].audio_sha256_after == pre_hash
        assert hash_mp3_audio_frames(mp3_path) == pre_hash

        # Last 128 audio bytes must be 100% bit-exact unchanged!
        written_bytes = mp3_path.read_bytes()
        assert written_bytes[-128:] == audio_tail_128

        # Undo restores exact original file bytes without touching audio.
        undo_res = undo_write_batch(store, res.batch_id)
        assert undo_res.status == "reverted"
        assert mp3_path.read_bytes() == orig_bytes
    finally:
        store.close()


# --- 4. R2-META-2 / META-2 / META-20 / R2-META-7
def test_nul_padded_ixml_control_chars_partial_block_and_dtd_guards(tmp_path: Path):
    sfx = tmp_path / "ixml_cases"
    pt_ixml = (
        b"<?xml version='1.0' encoding='UTF-8'?>"
        b"<BWFXML><IXML_VERSION>1.50</IXML_VERSION>"
        b"<SCENE>SC05</SCENE><TAKE>03</TAKE><TAPE>T09</TAPE>"
        b"<TRACK_LIST><TRACK><NAME>Boom</NAME></TRACK></TRACK_LIST>"
        b"</BWFXML>\x00\x00\x00\x00"
    )
    pt_wav = _make_wav(sfx / "protools_nul.wav", after_data=(_chunk(b"iXML", pt_ixml),))
    pt_hash = hash_wav_data_chunk(pt_wav)

    broken_ixml = b"<BWFXML><SCENE>MustKeep</SCENE><UNCLOSED>"
    broken_wav = _make_wav(sfx / "broken_ixml.wav", after_data=(_chunk(b"iXML", broken_ixml),))
    broken_orig_bytes = broken_wav.read_bytes()

    # Check Pro Tools NUL-padded iXML parses cleanly as OK.
    em_pt = read_embedded_metadata(pt_wav)
    assert em_pt.status is EmbeddedStatus.OK
    assert {v.source: v.value for v in em_pt.values}["embedded:ixml:SCENE"] == "SC05"

    db_path = tmp_path / "ixml.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}

        # Write-back on Pro Tools NUL-padded iXML preserves SCENE/TAKE/TAPE & supports clean undo.
        store.update_file_metadata(
            recs["protools_nul.wav"].id, {"notes": "Bell\x07Cleaned", "cat_id": "UIButton"}
        )
        res = execute_write_back(store, [recs["protools_nul.wav"].id])
        assert res.status == "committed"
        assert hash_wav_data_chunk(pt_wav) == pt_hash

        em_after = read_embedded_metadata(pt_wav)
        assert em_after.status is EmbeddedStatus.OK
        by_src = {v.source: v.value for v in em_after.values}
        assert by_src["embedded:ixml:SCENE"] == "SC05"
        assert by_src["embedded:ixml:TAKE"] == "03"
        assert by_src["embedded:ixml:TAPE"] == "T09"
        assert by_src["embedded:ixml:USER:NOTES"] == "BellCleaned"

        undo_res = undo_write_batch(store, res.batch_id)
        assert undo_res.status == "reverted"
        assert hash_wav_data_chunk(pt_wav) == pt_hash
        restored_ixml = [body for cid, body in _walk_riff_cids(pt_wav) if cid == b"iXML"][0]
        assert restored_ixml == pt_ixml

        # Corrupt existing iXML aborts write-back instead of silently wiping <SCENE>.
        store.update_file_metadata(recs["broken_ixml.wav"].id, {"notes": "TryEdit"})
        res_broken = execute_write_back(store, [recs["broken_ixml.wav"].id])
        assert res_broken.status == "failed"
        assert broken_wav.read_bytes() == broken_orig_bytes
    finally:
        store.close()

    # META-2: _write_wav_chunks_atomic rejects PARTIAL self-check (e.g. raw XML with \x07).
    partial_guard_wav = _make_wav(
        sfx / "partial_guard.wav",
        before_data=(_chunk(b"bext", _build_bext_raw(description="Good")),),
    )
    orig_partial_bytes = partial_guard_wav.read_bytes()
    bad_ctrl_ixml = b"<BWFXML><USER><NOTES>Bad\x07Char</NOTES></USER></BWFXML>"
    with pytest.raises(ValueError, match="自检未通过"):
        _write_wav_chunks_atomic(
            partial_guard_wav,
            new_bext=None,
            new_info=None,
            new_ixml=bad_ctrl_ixml,
            drop_absent_managed=False,
            verify_embedded=True,
        )
    assert partial_guard_wav.read_bytes() == orig_partial_bytes

    # META-20 & R2-META-7: >8 KB leading comment cannot bypass DTD/ENTITY guard in read or write.
    dtd_payload = (
        b"<?xml version='1.0'?>"
        + b"<!-- "
        + (b"A" * 10000)
        + b" -->"
        + b"<!DOCTYPE BWFXML [<!ENTITY e 'lololol'>]>"
        + b"<BWFXML><SCENE>&e;</SCENE></BWFXML>"
    )
    dtd_wav = _make_wav(sfx / "dtd_after_8kb.wav", after_data=(_chunk(b"iXML", dtd_payload),))
    dtd_meta = read_embedded_metadata(dtd_wav)
    assert dtd_meta.status is EmbeddedStatus.MALFORMED
    assert dtd_meta.values == ()
    assert any("DOCTYPE" in note for note in dtd_meta.notes)

    with pytest.raises(ValueError, match="DTD|实体|解析失败"):
        _build_ixml_body(dtd_payload, {"notes": "x"}, modified_fields={"notes"})


# --- 5. R2-LIB-4 / META-6 / R2-META-6 / META-7 / META-22
def test_id3_itunnorm_case_insensitive_txxx_v1_only_v24_aiff_v23_and_vorbis_pairs(tmp_path: Path):
    sfx = tmp_path / "tags"
    sfx.mkdir(parents=True)

    # 5a. MP3 v2.4 with COMM:iTunNORM, COMM:iTunSMPB, COMM::zho, lowercase TXXX:description.
    mp3_v24 = sfx / "v24_itun.mp3"
    mp3_v24.write_bytes(_make_mp3_frames(6))
    id3 = ID3()
    id3.add(COMM(encoding=3, lang="eng", desc="iTunNORM", text=["00000210 00000210"]))
    id3.add(COMM(encoding=3, lang="eng", desc="iTunSMPB", text=["00000000 00000210"]))
    id3.add(COMM(encoding=3, lang="zho", desc="", text=["保留多语言注释"]))
    id3.add(TXXX(encoding=3, desc="description", text=["OLD_LOWER"]))
    id3.save(str(mp3_v24), v1=0, v2_version=4)
    v24_hash = compute_audio_hash(mp3_v24, "mp3")

    # 5b. MP3 with ONLY COMM:iTunNORM must not pollute description.
    mp3_itun_only = sfx / "itun_only.mp3"
    mp3_itun_only.write_bytes(_make_mp3_frames(6))
    id3_itun = ID3()
    id3_itun.add(COMM(encoding=3, lang="eng", desc="iTunNORM", text=["00000210 00000210"]))
    id3_itun.save(str(mp3_itun_only), v1=0, v2_version=3)
    assert _read_non_wav_tags(mp3_itun_only) == ("", "", [])

    # 5c. ID3v1-only MP3 (no ID3v2 header).
    mp3_v1_only = sfx / "v1_only.mp3"
    v1_footer = _make_id3v1_footer(
        title="V1Title", artist="V1Artist", album="V1Album", comment="V1Comment"
    )
    v1_orig_bytes = _make_mp3_frames(6) + v1_footer
    mp3_v1_only.write_bytes(v1_orig_bytes)
    v1_hash = compute_audio_hash(mp3_v1_only, "mp3")

    # 5d. AIFF with ID3v2.3.
    aiff_v23 = _make_aiff(sfx / "keep_v23.aiff")
    af = AIFF(str(aiff_v23))
    af.add_tags()
    af.tags.add(TIT2(encoding=3, text=["AiffTitle"]))
    af.tags.update_to_v23()
    af.save(v2_version=3)
    assert AIFF(str(aiff_v23)).tags.version == (2, 3, 0)
    aiff_hash = compute_audio_hash(aiff_v23, "aiff")

    # 5e. FLAC with distinct DESCRIPTION vs COMMENT (META-22).
    flac_pairs = sfx / "paired_tags.flac"
    sr = 16000
    sf.write(str(flac_pairs), np.zeros(1600, dtype=np.float32), sr)
    fl = FLAC(str(flac_pairs))
    fl["DESCRIPTION"] = ["PrimaryDesc"]
    fl["COMMENT"] = ["DistinctComment"]
    fl.save()
    flac_hash = compute_audio_hash(flac_pairs, "flac")

    db_path = tmp_path / "tags.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=20)}

        assert recs["itun_only.mp3"].description == ""
        assert recs["v24_itun.mp3"].description == "OLD_LOWER"

        # Edit description on v2.4 MP3: lowercase TXXX replaced, iTun* & zho kept, v2.4 kept.
        store.update_file_metadata(recs["v24_itun.mp3"].id, {"description": "NEW_DESC"})
        # Edit cat_id on v1-only MP3, notes on AIFF v2.3, cat_id on FLAC.
        store.update_file_metadata(recs["v1_only.mp3"].id, {"cat_id": "UIClick"})
        store.update_file_metadata(recs["keep_v23.aiff"].id, {"notes": "KeepV23"})
        store.update_file_metadata(recs["paired_tags.flac"].id, {"cat_id": "UIButton"})

        res = execute_write_back(store)
        assert res.status == "committed"
        assert len(res.succeeded) == 4

        # Verify MP3 v2.4
        assert compute_audio_hash(mp3_v24, "mp3") == v24_hash
        id3_after = ID3(str(mp3_v24))
        assert id3_after.version == (2, 4, 0)
        assert "TXXX:description" not in id3_after
        assert _read_non_wav_tags(mp3_v24)[0] == "NEW_DESC"
        comm_keys = {(f.desc, f.lang): list(f.text) for f in id3_after.getall("COMM")}
        assert comm_keys[("iTunNORM", "eng")] == ["00000210 00000210"]
        assert comm_keys[("iTunSMPB", "eng")] == ["00000000 00000210"]
        assert comm_keys[("", "zho")] == ["保留多语言注释"]
        assert comm_keys[("", "eng")] == ["NEW_DESC"]

        # Verify ID3v1-only MP3 keeps Artist/Album/Comment and exact audio hash
        assert compute_audio_hash(mp3_v1_only, "mp3") == v1_hash
        v1_after_id3 = ID3(str(mp3_v1_only))
        assert str(v1_after_id3["TPE1"]) == "V1Artist"
        assert str(v1_after_id3["TALB"]) == "V1Album"
        assert mp3_v1_only.read_bytes()[-128:] == v1_footer

        # Verify AIFF stayed v2.3 (NOT upgraded to v2.4)
        assert compute_audio_hash(aiff_v23, "aiff") == aiff_hash
        assert AIFF(str(aiff_v23)).tags.version == (2, 3, 0)

        # Verify FLAC kept distinct DESCRIPTION & COMMENT (META-22)
        assert compute_audio_hash(flac_pairs, "flac") == flac_hash
        fl_after = FLAC(str(flac_pairs))
        assert fl_after["DESCRIPTION"] == ["PrimaryDesc"]
        assert fl_after["COMMENT"] == ["DistinctComment"]
        assert fl_after["CATID"] == ["UIButton"]

        # Undo restores v1-only MP3 byte-for-byte (no v2 header), v2.4 lowercase TXXX, AIFF v2.3.
        undo_res = undo_write_batch(store, res.batch_id)
        assert undo_res.status == "reverted"
        assert mp3_v1_only.read_bytes() == v1_orig_bytes
        assert not mp3_v1_only.read_bytes().startswith(b"ID3")
        id3_undone = ID3(str(mp3_v24))
        assert id3_undone.version == (2, 4, 0)
        assert "TXXX:description" in id3_undone
        assert "TXXX:DESCRIPTION" not in id3_undone
        assert AIFF(str(aiff_v23)).tags.version == (2, 3, 0)
    finally:
        store.close()


# --- 6. META-8: Ogg streaming / chained / multiplexed / trailing garbage
def test_ogg_streaming_hash_chained_multiplexed_and_trailing_garbage(tmp_path: Path):
    # Chained Ogg: stream 1 (serial=1) + stream 2 (serial=2), each with \x03vorbis comment.
    def _build_chained(comment2: bytes, audio2: bytes) -> bytes:
        s1 = (
            _make_ogg_page(serial=1, seq=0, header_type=0x02, packets=[b"\x01vorbis_id_1"])
            + _make_ogg_page(
                serial=1, seq=1, header_type=0x00, packets=[b"\x03vorbis_comment_1", b"audio_1"]
            )
            + _make_ogg_page(serial=1, seq=2, header_type=0x04, packets=[b"audio_1_end"])
        )
        s2 = (
            _make_ogg_page(serial=2, seq=0, header_type=0x02, packets=[b"\x01vorbis_id_2"])
            + _make_ogg_page(serial=2, seq=1, header_type=0x00, packets=[comment2, audio2])
            + _make_ogg_page(serial=2, seq=2, header_type=0x04, packets=[b"audio_2_end"])
        )
        return s1 + s2

    c1 = tmp_path / "chained1.ogg"
    c2 = tmp_path / "chained2.ogg"
    c3 = tmp_path / "chained3.ogg"
    c1.write_bytes(_build_chained(b"\x03vorbis_OLD_COMMENT", b"audio_2"))
    c2.write_bytes(_build_chained(b"\x03vorbis_NEW_LONGER_COMMENT_XYZ", b"audio_2"))
    c3.write_bytes(_build_chained(b"\x03vorbis_OLD_COMMENT", b"audio_2_CHANGED"))

    assert hash_ogg_audio_packets(c1) == hash_ogg_audio_packets(c2)
    assert hash_ogg_audio_packets(c1) != hash_ogg_audio_packets(c3)

    # Multiplexed Ogg: interleaved pages of serial 10 (Opus) and serial 20 (Opus).
    def _build_mux(tag_a: bytes, tag_b: bytes) -> bytes:
        return (
            _make_ogg_page(serial=10, seq=0, header_type=0x02, packets=[b"OpusHead_A"])
            + _make_ogg_page(serial=20, seq=0, header_type=0x02, packets=[b"OpusHead_B"])
            + _make_ogg_page(serial=10, seq=1, header_type=0x00, packets=[tag_a, b"pcmA"])
            + _make_ogg_page(serial=20, seq=1, header_type=0x00, packets=[tag_b, b"pcmB"])
            + _make_ogg_page(serial=10, seq=2, header_type=0x04, packets=[b"endA"])
            + _make_ogg_page(serial=20, seq=2, header_type=0x04, packets=[b"endB"])
        )

    m1 = tmp_path / "mux1.opus"
    m2 = tmp_path / "mux2.opus"
    m1.write_bytes(_build_mux(b"OpusTags_A1", b"OpusTags_B1"))
    m2.write_bytes(_build_mux(b"OpusTags_A2_CHANGED", b"OpusTags_B2_CHANGED"))
    assert hash_ogg_audio_packets(m1) == hash_ogg_audio_packets(m2)

    # Trailing 1..26 bytes must raise ValueError instead of being silently ignored.
    bad_tail = tmp_path / "bad_tail.ogg"
    bad_tail.write_bytes(c1.read_bytes() + b"JUNK_20_BYTES_TAIL!!")
    with pytest.raises(ValueError, match="截断|多余"):
        hash_ogg_audio_packets(bad_tail)


# --- 7. META-3/4/5/14/15/23/26 / R2-META-9 / R2-META-12(b)
def test_write_back_atomicity_partial_undo_rename_undo_dirty_exact_and_wav_edge_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sfx = tmp_path / "wb_edge"
    wav1 = _make_wav(
        sfx / "one.wav",
        before_data=(
            _chunk(b"bext", _build_bext_raw(description="OrigDesc1")),
            _chunk(b"bext", _build_bext_raw(description="SecondBextPreserved")),
            _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"KeepFxName\x00")),
        ),
    )
    wav2 = _make_wav(sfx / "two.wav", before_data=(_chunk(b"bext", b""),))  # 0-byte bext (META-23)

    db_path = tmp_path / "wb_edge.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
        id1 = recs["one.wav"].id
        id2 = recs["two.wav"].id

        # META-14: edit only `notes` + explicit clear `description=""` (leaving `fx_name` clean).
        store.update_file_metadata(id1, {"notes": "N1", "description": ""})
        store.update_file_metadata(id2, {"notes": "N2"})

        # META-3: if file audio changes after preview, execute computes a fresh pre_hash.
        real_preview = build_write_back_preview(store)
        monkeypatch.setattr(
            writer_mod, "build_write_back_preview", lambda _s, _ids=None: real_preview
        )
        # Re-write wav2 with different PCM (keeping 0-byte bext) after preview was already taken!
        _make_wav(wav2, freq=880.0, before_data=(_chunk(b"bext", b""),))
        fresh_hash2 = hash_wav_data_chunk(wav2)

        res = execute_write_back(store)
        assert res.status == "committed"
        assert len(res.succeeded) == 2
        assert {o.file_id: o.audio_sha256_after for o in res.succeeded}[id2] == fresh_hash2

        # META-15: second duplicate `bext` chunk was preserved on disk!
        bext_chunks = [body for cid, body in _walk_riff_cids(wav1) if cid == b"bext"]
        assert len(bext_chunks) == 2
        assert bext_chunks[1][:256].rstrip(b"\x00") == b"SecondBextPreserved"

        # META-5: rename wav1 before undo -> undo resolves new path via store.get_file(fid).
        ren_res = execute_batch_rename(store, [id1], "renamed_{OrigName}")
        assert ren_res.status == "committed"
        renamed_wav1 = sfx / "renamed_one.wav"
        assert renamed_wav1.exists()

        # META-4: read-only wav2 causes partial undo failure -> status = 'partial_reverted'.
        os.chmod(wav2, stat.S_IREAD)
        try:
            u1 = undo_write_batch(store, res.batch_id)
            assert u1.status == "partial_reverted"
            assert len(u1.restored) == 1 and u1.restored[0].file_id == id1
            assert len(u1.failed) == 1 and u1.failed[0].file_id == id2
            assert store.get_write_batch(res.batch_id).status == "partial_reverted"

            # META-14: undo restores exact dirty edits (including ''), leaving fx_name clean.
            dirty_map_1 = {f: v for f, v, _s, d in store.get_metadata_field_rows(id1) if d}
            assert dirty_map_1 == {"notes": "N1", "description": ""}
        finally:
            os.chmod(wav2, stat.S_IREAD | stat.S_IWRITE)

        # Retry undo on 'partial_reverted' succeeds for remaining wav2 & transitions to 'reverted'!
        u2 = undo_write_batch(store, res.batch_id)
        assert u2.status == "reverted"
        assert len(u2.restored) == 1 and u2.restored[0].file_id == id2
        assert len(u2.failed) == 0

        # META-23: 0-byte bext chunk was faithfully restored on wav2!
        wav2_bexts = [body for cid, body in _walk_riff_cids(wav2) if cid == b"bext"]
        assert wav2_bexts == [b""]

        # R2-META-9: undo rejects failed/pending/reverted batches.
        store.create_write_batch("b_fail", file_count=0, backup_dir=str(tmp_path), status="failed")
        store.create_write_batch("b_pend", file_count=0, backup_dir=str(tmp_path), status="pending")
        with pytest.raises(ValueError, match="已撤销"):
            undo_write_batch(store, res.batch_id)
        with pytest.raises(ValueError, match="仅支持撤销"):
            undo_write_batch(store, "b_fail")
        with pytest.raises(ValueError, match="仅支持撤销"):
            undo_write_batch(store, "b_pend")
    finally:
        store.close()

    # R2-META-12(b): drop_absent_managed=False with new_bext=None preserves existing bext.
    keep_wav = _make_wav(
        sfx / "keep_bext.wav",
        before_data=(_chunk(b"bext", _build_bext_raw(description="KeepMe")),),
    )
    _write_wav_chunks_atomic(
        keep_wav,
        new_bext=None,
        new_info=None,
        new_ixml=None,
        drop_absent_managed=False,
    )
    assert read_embedded_metadata(keep_wav).description == "KeepMe"

    # META-26: _read_wav_managed_chunks enforces MAX_METADATA_CHUNK_BYTES.
    monkeypatch.setattr(writer_mod, "MAX_METADATA_CHUNK_BYTES", 64)
    with pytest.raises(ValueError, match="超过大小上限"):
        _read_wav_managed_chunks(keep_wav)


# --- 8. META-1 [P0] / META-12 / R2-META-4 / R2-META-5 / META-13
def test_batch_rename_cyclic_rollback_db_rollback_conflicts_chained_undo_and_reserved_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # META-13: Windows reserved device names with dots/spaces are sanitized.
    assert sanitize_filename_stem("CON.impact").startswith("_")
    assert sanitize_filename_stem("CON .foo").startswith("_")
    assert sanitize_filename_stem("NUL   .wav").startswith("_")
    assert sanitize_filename_stem("COM1.txt").startswith("_")

    sfx = tmp_path / "ren_safety"
    p_a = _make_wav(sfx / "alpha.wav", freq=220.0)
    p_b = _make_wav(sfx / "beta.wav", freq=440.0)
    p_c = _make_wav(sfx / "gamma.wav", freq=880.0)
    bytes_a = p_a.read_bytes()
    bytes_b = p_b.read_bytes()
    bytes_c = p_c.read_bytes()

    db_path = tmp_path / "ren_safety.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
        id_a = recs["alpha.wav"].id
        id_b = recs["beta.wav"].id
        id_c = recs["gamma.wav"].id

        # META-1 [P0]: Cyclic swap (alpha<->beta) + (gamma->delta) with Phase 2 failure on delta.
        store.update_file_metadata(id_a, {"fx_name": "beta"})
        store.update_file_metadata(id_b, {"fx_name": "alpha"})
        store.update_file_metadata(id_c, {"fx_name": "delta"})

        real_rename = os.rename

        def _fail_delta_phase2(src, dst):
            if Path(dst).name == "delta.wav":
                raise OSError("simulated Phase 2 failure on delta")
            return real_rename(src, dst)

        monkeypatch.setattr(rename_mod.os, "rename", _fail_delta_phase2)
        res_fail = execute_batch_rename(store, [id_a, id_b, id_c], "{FXName}")
        monkeypatch.setattr(rename_mod.os, "rename", real_rename)

        assert res_fail.status == "failed"
        assert p_a.read_bytes() == bytes_a
        assert p_b.read_bytes() == bytes_b
        assert p_c.read_bytes() == bytes_c
        assert not list(sfx.glob(".r_*"))
        assert store.get_file(id_a).filename == "alpha.wav"
        assert store.get_file(id_b).filename == "beta.wav"
        assert store.get_file(id_c).filename == "gamma.wav"

        # R2-META-9: undo_rename_batch rejects 'failed' batch.
        with pytest.raises(ValueError, match="仅支持撤销"):
            undo_rename_batch(store, res_fail.batch_id)

        # META-12: DB failure after _two_phase_rename automatically rolls back disk!
        real_apply_db = store.apply_file_renames_db
        monkeypatch.setattr(
            store,
            "apply_file_renames_db",
            lambda _pairs: (_ for _ in ()).throw(RuntimeError("DB locked")),
        )
        res_db_fail = execute_batch_rename(store, [id_a, id_b], "{FXName}")
        monkeypatch.setattr(store, "apply_file_renames_db", real_apply_db)
        assert res_db_fail.status == "failed"
        assert p_a.read_bytes() == bytes_a
        assert p_b.read_bytes() == bytes_b
        assert store.get_file(id_a).filename == "alpha.wav"
        assert store.get_file(id_b).filename == "beta.wav"

        # R2-META-4: Offline DB record occupying target rel_path is flagged as conflict in preview.
        p_c.unlink()  # gamma.wav deleted on disk, but DB still holds rel_path='gamma.wav'!
        store.update_file_metadata(id_a, {"fx_name": "gamma"})
        prev_db_conflict = build_rename_preview(store, [id_a], "{FXName}", collision_policy="error")
        assert prev_db_conflict.conflict_count == 1
        prev_auto = build_rename_preview(store, [id_a], "{FXName}", collision_policy="auto_suffix")
        assert prev_auto.conflict_count == 0
        assert prev_auto.items[0].new_filename == "gamma_01.wav"

        # Restore gamma.wav and test R2-META-5 chained rename misbinding rejection!
        p_c.write_bytes(bytes_c)
        store.update_file_metadata(id_a, {"fx_name": "mid"})
        b1 = execute_batch_rename(store, [id_a], "{FXName}")
        assert b1.status == "committed"

        store.update_file_metadata(id_a, {"fx_name": "final"})
        b2 = execute_batch_rename(store, [id_a], "{FXName}")
        assert b2.status == "committed"

        store.update_file_metadata(id_b, {"fx_name": "mid"})
        b3 = execute_batch_rename(store, [id_b], "{FXName}")
        assert b3.status == "committed"

        # Undoing b1 now must be REFUSED because id_a is at 'final.wav' (not 'mid.wav')!
        with pytest.raises(ValueError, match="不一致|拒绝撤销"):
            undo_rename_batch(store, b1.batch_id)
        assert (sfx / "mid.wav").read_bytes() == bytes_b
        assert (sfx / "final.wav").read_bytes() == bytes_a
        assert store.get_file(id_b).filename == "mid.wav"
        assert store.get_file(id_a).filename == "final.wav"

        # META-12 on undo: DB failure during undo_rename_batch rolls back disk!
        monkeypatch.setattr(
            store,
            "apply_file_renames_db",
            lambda _pairs: (_ for _ in ()).throw(RuntimeError("DB locked on undo")),
        )
        with pytest.raises(RuntimeError, match="DB locked on undo"):
            undo_rename_batch(store, b3.batch_id)
        monkeypatch.setattr(store, "apply_file_renames_db", real_apply_db)
        assert (sfx / "mid.wav").read_bytes() == bytes_b
        assert not (sfx / "beta.wav").exists()
        assert store.get_file(id_b).filename == "mid.wav"

        # R2-META-5: undo_rename_batch resolves dynamic path after relocate_root!
        moved_sfx = tmp_path / "relocated_sfx"
        sfx.rename(moved_sfx)
        store.relocate_root(root.id, moved_sfx)
        undo_b3 = undo_rename_batch(store, b3.batch_id)
        assert undo_b3.status == "reverted"
        assert (moved_sfx / "beta.wav").read_bytes() == bytes_b
        assert not (moved_sfx / "mid.wav").exists()
        assert store.get_file(id_b).filename == "beta.wav"
    finally:
        store.close()


def test_meta3_post_replace_rollback_incremental_manifest_and_oserror_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sfx = tmp_path / "meta3"
    wav1 = _make_wav(
        sfx / "first.wav",
        before_data=(_chunk(b"bext", _build_bext_raw(description="OrigFirst")),),
    )
    wav2 = _make_wav(
        sfx / "second.wav",
        before_data=(_chunk(b"bext", _build_bext_raw(description="OrigSecond")),),
    )
    orig_bytes_1 = wav1.read_bytes()
    orig_bytes_2 = wav2.read_bytes()

    db_path = tmp_path / "meta3.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
        id1 = recs["first.wav"].id
        id2 = recs["second.wav"].id

        # 1. Simulate DB sync failure after os.replace -> manifest already records wav1.
        store.update_file_metadata(id1, {"notes": "WrittenBeforeDbCrash"})
        real_sync = store.sync_file_after_metadata_write

        def _fail_sync(*_args, **_kwargs):
            raise RuntimeError("simulated DB failure after os.replace")

        monkeypatch.setattr(store, "sync_file_after_metadata_write", _fail_sync)
        res_sync_err = execute_write_back(store, [id1])
        monkeypatch.setattr(store, "sync_file_after_metadata_write", real_sync)

        assert res_sync_err.status == "committed"
        assert len(res_sync_err.failed) == 1
        manifest_file = Path(res_sync_err.backup_dir) / "manifest.json"
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert len(manifest_data["entries"]) == 1
        assert manifest_data["entries"][0]["file_id"] == id1

        # Because manifest was persisted incrementally, undo restores wav1 cleanly!
        undo_sync = undo_write_batch(store, res_sync_err.batch_id)
        assert undo_sync.status == "reverted"
        assert wav1.read_bytes() == orig_bytes_1

        # 2. Simulate post-replace hash mismatch on wav2 -> auto-rollback restores wav2 from backup!
        store.update_file_metadata(id2, {"notes": "PostHashMismatch"})
        real_compute = writer_mod.compute_audio_hash
        calls = {"n": 0}

        def _mismatch_post_hash(p: Path, ext: str, *, mp3_has_id3v1=None) -> str:
            if p == wav2:
                calls["n"] += 1
                # Call 1 is preview; call 2 is post-replace verification in execute_write_back.
                if calls["n"] >= 2:
                    return "f" * 64
            return real_compute(p, ext, mp3_has_id3v1=mp3_has_id3v1)

        monkeypatch.setattr(writer_mod, "compute_audio_hash", _mismatch_post_hash)
        res_rb = execute_write_back(store, [id2])
        monkeypatch.setattr(writer_mod, "compute_audio_hash", real_compute)

        assert res_rb.status == "failed"
        assert "自动回滚" in res_rb.failed[0].message
        assert wav2.read_bytes() == orig_bytes_2

        # 3. R2-META-8: OSError from Path.stat returns False cleanly.
        def _boom_stat(self, *args, **kwargs):
            raise OSError("network drive disconnected")

        monkeypatch.setattr(Path, "stat", _boom_stat)
        assert writer_mod._is_writable_file(wav1) is False
        assert rename_mod._can_write_file(wav1) is False
    finally:
        store.close()


def test_id3v1_clear_all_fields_and_windows_replace_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sfx = tmp_path / "v1_clear"
    sfx.mkdir(parents=True)

    # 1. ID3v1-only MP3 with only Title set: clearing fx_name="" must actually clear on disk.
    v1_only_mp3 = sfx / "v1_title_only.mp3"
    v1_title_footer = _make_id3v1_footer(
        title="V1Only", artist="", album="", year="", comment="", genre=255
    )
    orig_v1_only = _make_mp3_frames(6) + v1_title_footer
    v1_only_mp3.write_bytes(orig_v1_only)
    hash_v1_only = compute_audio_hash(v1_only_mp3, "mp3")

    # 2. ID3v2 + ID3v1.1 MP3: clearing sole ID3v2 COMM clears v1 comment while keeping year/trk.
    v2_v1_mp3 = sfx / "v2_plus_v11.mp3"
    v11_footer = bytearray(
        _make_id3v1_footer(
            title="", artist="", album="", year="2023", comment="V1OldComm", genre=255
        )
    )
    v11_footer[125] = 0
    v11_footer[126] = 7  # ID3v1.1 track 7
    v2_tag = ID3()
    v2_tag.add(COMM(encoding=3, lang="eng", desc="", text=["V2Desc"]))
    v2_bytes = writer_mod._serialize_id3v2_bytes(v2_tag, 3)
    orig_v2_v1 = v2_bytes + _make_mp3_frames(6) + bytes(v11_footer)
    v2_v1_mp3.write_bytes(orig_v2_v1)
    hash_v2_v1 = compute_audio_hash(v2_v1_mp3, "mp3")

    db_path = tmp_path / "v1_clear.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
        id_v1 = recs["v1_title_only.mp3"].id
        id_v2 = recs["v2_plus_v11.mp3"].id

        assert store.get_canonical_metadata(id_v1)["fx_name"][0] == "V1Only"
        assert store.get_canonical_metadata(id_v2)["description"][0] == "V2Desc"

        store.update_file_metadata(id_v1, {"fx_name": ""})
        store.update_file_metadata(id_v2, {"description": ""})

        # Track manifest atomic writes: 2 files -> exactly 2 manifest writes (no redundant 3rd/4th).
        real_write_json = writer_mod._write_json_atomic
        manifest_writes = {"n": 0}

        def _spy_write_json(target: Path, data: dict) -> None:
            if target.name == "manifest.json":
                manifest_writes["n"] += 1
            real_write_json(target, data)

        monkeypatch.setattr(writer_mod, "_write_json_atomic", _spy_write_json)
        res = execute_write_back(store)
        monkeypatch.setattr(writer_mod, "_write_json_atomic", real_write_json)

        assert res.status == "committed"
        assert len(res.succeeded) == 2
        assert manifest_writes["n"] == 2

        assert compute_audio_hash(v1_only_mp3, "mp3") == hash_v1_only
        assert _read_non_wav_tags(v1_only_mp3) == ("", "", [])
        assert store.get_canonical_metadata(id_v1)["fx_name"][0] == ""

        assert compute_audio_hash(v2_v1_mp3, "mp3") == hash_v2_v1
        assert _read_non_wav_tags(v2_v1_mp3)[0] == ""
        tail_v11 = v2_v1_mp3.read_bytes()[-128:]
        assert tail_v11[93:97] == b"2023"
        assert tail_v11[125] == 0 and tail_v11[126] == 7
        assert tail_v11[97:125].strip(b"\x00") == b""

        # Undo restores both MP3 files 100% byte-for-byte.
        undo_res = undo_write_batch(store, res.batch_id)
        assert undo_res.status == "reverted"
        assert v1_only_mp3.read_bytes() == orig_v1_only
        assert v2_v1_mp3.read_bytes() == orig_v2_v1
    finally:
        store.close()

    # 3. Windows _replace_file_atomic retries transient PermissionError and succeeds.
    src_f = tmp_path / "tmp_src.bin"
    dst_f = tmp_path / "dst_target.bin"
    src_f.write_bytes(b"new-bytes")
    dst_f.write_bytes(b"old-bytes")
    real_replace = os.replace
    attempts = {"n": 0}

    def _flaky_replace(s, d):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise PermissionError(13, "transient sharing lock")
        return real_replace(s, d)

    monkeypatch.setattr(writer_mod.os, "name", "nt")
    monkeypatch.setattr(writer_mod.os, "replace", _flaky_replace)
    monkeypatch.setattr(writer_mod.time, "sleep", lambda _d: None)
    writer_mod._replace_file_atomic(src_f, dst_f)
    assert attempts["n"] == 3
    assert dst_f.read_bytes() == b"new-bytes"


def test_id3v2_plus_id3v1_single_field_clear_and_update_no_resurrection(tmp_path: Path):
    sfx = tmp_path / "mp3_dual"
    sfx.mkdir(parents=True)

    # Build ID3v2 (TIT2 + COMM) + audio + ID3v1.1 (title + comment + year + track 7).
    v11_footer = bytearray(
        _make_id3v1_footer(
            title="V1Title",
            artist="V1Artist",
            album="V1Album",
            year="2023",
            comment="V1OldComment",
            genre=12,
        )
    )
    v11_footer[125] = 0
    v11_footer[126] = 7
    v2_tag = ID3()
    v2_tag.add(TIT2(encoding=3, text=["KeepFxName"]))
    v2_tag.add(COMM(encoding=3, lang="eng", desc="", text=["OldV2Desc"]))
    v2_bytes = writer_mod._serialize_id3v2_bytes(v2_tag, 3)

    audio_frames = _make_mp3_frames(6)
    orig_bytes = v2_bytes + audio_frames + bytes(v11_footer)

    mp3_clear = sfx / "dual_clear.mp3"
    mp3_clear.write_bytes(orig_bytes)
    hash_clear = compute_audio_hash(mp3_clear, "mp3")

    mp3_update = sfx / "dual_update.mp3"
    mp3_update.write_bytes(orig_bytes)
    hash_update = compute_audio_hash(mp3_update, "mp3")

    db_path = tmp_path / "mp3_dual.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
        id_clear = recs["dual_clear.mp3"].id
        id_update = recs["dual_update.mp3"].id

        # 1. Clear ONLY description="" while keeping fx_name="KeepFxName" (out_v2 non-empty!).
        store.update_file_metadata(id_clear, {"description": ""})
        res_clear = execute_write_back(store, [id_clear])
        assert res_clear.status == "committed"
        assert compute_audio_hash(mp3_clear, "mp3") == hash_clear

        baseline_clear = writer_mod._read_disk_canonical_baseline(mp3_clear, "mp3")
        assert baseline_clear["description"] == ""
        assert baseline_clear["fx_name"] == "KeepFxName"
        canon_clear = store.get_canonical_metadata(id_clear)
        assert canon_clear["description"][0] == ""
        assert canon_clear["fx_name"][0] == "KeepFxName"

        # Verify ID3v1.1 comment cleared while Year/Track & 128B boundary preserved.
        tail = mp3_clear.read_bytes()[-128:]
        assert tail[:3] == b"TAG"
        assert tail[93:97] == b"2023"
        assert tail[125] == 0 and tail[126] == 7
        assert tail[97:125].strip(b"\x00") == b""

        # Undo restores exact original MP3 bytes and description recovers on disk.
        undo_clear = undo_write_batch(store, res_clear.batch_id)
        assert undo_clear.status == "reverted"
        assert mp3_clear.read_bytes() == orig_bytes
        assert compute_audio_hash(mp3_clear, "mp3") == hash_clear
        restored_baseline = writer_mod._read_disk_canonical_baseline(mp3_clear, "mp3")
        assert restored_baseline["description"] == "OldV2Desc"
        assert restored_baseline["fx_name"] == "KeepFxName"

        # 2. Update ONLY description="NewComm": readback returns "NewComm" (no v1 pollution).
        store.update_file_metadata(id_update, {"description": "NewComm"})
        res_update = execute_write_back(store, [id_update])
        assert res_update.status == "committed"
        assert compute_audio_hash(mp3_update, "mp3") == hash_update

        baseline_upd = writer_mod._read_disk_canonical_baseline(mp3_update, "mp3")
        assert baseline_upd["description"] == "NewComm"
        assert baseline_upd["fx_name"] == "KeepFxName"
        canon_upd = store.get_canonical_metadata(id_update)
        assert canon_upd["description"][0] == "NewComm"
        assert canon_upd["fx_name"][0] == "KeepFxName"
    finally:
        store.close()


def test_legacy_113m_bwf_edit_fx_name_and_ucs_preserves_description_online_and_offline(
    tmp_path: Path,
):
    sfx = tmp_path / "legacy_bwf_fx"
    bext_real = _build_bext_raw(
        description="Heavy Metal Door Slam",
        originator="BoomStudio",
        version=1,
    )
    wav_online = _make_wav(
        sfx / "METLCrsh_DoorHit_Boom_Pack.wav",
        before_data=(_chunk(b"bext", bext_real),),
    )
    wav_offline = _make_wav(
        sfx / "METLCrsh_DoorOff_Boom_Pack.wav",
        before_data=(_chunk(b"bext", bext_real),),
    )
    wav_batch_online = _make_wav(
        sfx / "batch_online.wav",
        before_data=(_chunk(b"bext", bext_real),),
    )
    wav_batch_offline = _make_wav(
        sfx / "batch_offline.wav",
        before_data=(_chunk(b"bext", bext_real),),
    )
    # Offline legacy BWF with empty bext.Description and only INAM (rec.description == old_fx).
    bext_empty = _build_bext_raw(description="", originator="StudioX", version=1)
    wav_inam_only = _make_wav(
        sfx / "inam_only_offline.wav",
        before_data=(
            _chunk(b"bext", bext_empty),
            _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"OldInamFx\x00")),
        ),
    )

    db_path = tmp_path / "legacy_fx.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=20)}
        id_on = recs[wav_online.name].id
        id_off = recs[wav_offline.name].id
        id_bon = recs[wav_batch_online.name].id
        id_boff = recs[wav_batch_offline.name].id
        id_inam = recs[wav_inam_only.name].id

        # Pollute all 5 rows to mimic legacy 1.13M DB ('embedded:bext' only, no subkeys).
        conn = store._conn()
        with conn:
            for fid in (id_on, id_off, id_bon, id_boff, id_inam):
                conn.execute(
                    "DELETE FROM metadata_fields "
                    "WHERE file_id = ? AND field LIKE 'embedded:bext:%'",
                    (fid,),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO metadata_fields("
                    "file_id, field, value, source, dirty, updated_at) "
                    "VALUES (?, 'embedded:bext', '1', 'embedded', 0, ?)",
                    (fid, time.time()),
                )

        # Take offline files off disk before edits.
        wav_offline.unlink()
        wav_batch_offline.unlink()
        wav_inam_only.unlink()

        # 1. Online legacy BWF: editing fx_name + UCS fields lazily upgrades embedded:bext:*.
        ucs_updates = {
            "cat_id": "METLCrsh",
            "category": "METAL",
            "subcategory": "CRASH",
            "fx_name": "DoorHit",
        }
        store.update_file_metadata(id_on, ucs_updates)
        assert store.get_file(id_on).description == "Heavy Metal Door Slam"
        assert store.get_canonical_metadata(id_on)["description"][0] == "Heavy Metal Door Slam"
        assert store.get_canonical_metadata(id_on)["fx_name"][0] == "DoorHit"
        on_fields = {f: v for f, v, _s in store.get_metadata_fields(id_on)}
        assert "embedded:bext" not in on_fields
        assert on_fields["embedded:bext:Description"] == "Heavy Metal Door Slam"
        assert on_fields["embedded:bext:Originator"] == "BoomStudio"

        # 2. Offline legacy BWF: editing fx_name + UCS preserves DB description, FTS5 & editor.
        store.update_file_metadata(id_off, {**ucs_updates, "fx_name": "DoorOff"})
        assert store.get_file(id_off).description == "Heavy Metal Door Slam"
        assert store.get_canonical_metadata(id_off)["description"][0] == "Heavy Metal Door Slam"
        assert store.get_canonical_metadata(id_off)["fx_name"][0] == "DoorOff"

        # 3. Batch fx_name update on mixed online + offline legacy BWF files.
        changed = store.batch_update_metadata([id_bon, id_boff], "fx_name", "set", "BatchFx")
        assert changed == 2
        assert store.get_file(id_bon).description == "Heavy Metal Door Slam"
        assert store.get_file(id_boff).description == "Heavy Metal Door Slam"
        assert store.get_canonical_metadata(id_bon)["description"][0] == "Heavy Metal Door Slam"
        assert store.get_canonical_metadata(id_boff)["description"][0] == "Heavy Metal Door Slam"
        bon_fields = {f for f, _v, _s in store.get_metadata_fields(id_bon)}
        assert "embedded:bext" not in bon_fields
        assert "embedded:bext:Description" in bon_fields

        # FTS5 still finds all 4 real BWF descriptions AND the newly edited fx_name!
        assert store.query_count(query="Heavy Metal") == 4
        assert store.query_count(query="DoorOff") == 1
        assert store.query_count(query="BatchFx") == 2

        # 4. Offline legacy BWF where files.description == old_fx_name updates cleanly.
        assert store.get_file(id_inam).description == "OldInamFx"
        store.update_file_metadata(id_inam, {"fx_name": "NewInamFx"})
        assert store.get_file(id_inam).description == "NewInamFx"

        # 5. Explicitly editing description="" on offline legacy BWF still suppresses fallback.
        store.update_file_metadata(id_off, {"description": ""})
        assert store.get_canonical_metadata(id_off)["description"][0] == ""
        assert store.get_file(id_off).description == "DoorOff"
    finally:
        store.close()


def test_undo_rename_batch_after_windows_parent_dir_case_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sfx = tmp_path / "case_undo"
    wav_a = _make_wav(sfx / "drums" / "a.wav", freq=220.0)
    wav_other = _make_wav(sfx / "other" / "stay.wav", freq=440.0)
    orig_bytes = wav_a.read_bytes()

    db_path = tmp_path / "case_undo.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
        id_a = recs["a.wav"].id
        id_other = recs["stay.wav"].id

        # Step 1: drums/a.wav -> drums/b.wav
        store.update_file_metadata(id_a, {"fx_name": "b"})
        batch = execute_batch_rename(store, [id_a], "{FXName}")
        assert batch.status == "committed"
        assert store.get_file(id_a).rel_path == "drums/b.wav"
        assert (sfx / "drums" / "b.wav").exists()

        # Step 2: Rename parent dir drums -> Drums (two-step safe across filesystems) & rescan.
        tmp_dir = sfx / "_drums_case_tmp"
        (sfx / "drums").rename(tmp_dir)
        tmp_dir.rename(sfx / "Drums")
        LibraryScanner(db_path).scan_root(root.id)

        rec_after_rescan = store.get_file(id_a)
        assert rec_after_rescan is not None
        assert rec_after_rescan.rel_path == "Drums/b.wav"

        # Step 3: On Windows (os.name == "nt"), undo succeeds and restores Drums/a.wav (not drums/).
        monkeypatch.setattr(rename_mod.os, "name", "nt")
        undo_res = undo_rename_batch(store, batch.batch_id)
        assert undo_res.status == "reverted"
        assert len(undo_res.restored) == 1
        assert (sfx / "Drums" / "a.wav").read_bytes() == orig_bytes
        assert not (sfx / "Drums" / "b.wav").exists()

        rec_undone = store.get_file(id_a)
        assert rec_undone is not None
        assert rec_undone.rel_path == "Drums/a.wav"
        assert rec_undone.filename == "a.wav"
        assert store.query_count(root_id=root.id, folder_rel_path="Drums") == 1

        # Step 4: True move to another directory is still strictly rejected on Windows!
        store.update_file_metadata(id_other, {"fx_name": "moved_src"})
        b_move = execute_batch_rename(store, [id_other], "{FXName}")
        assert b_move.status == "committed"
        src_moved = wav_other.parent / "moved_src.wav"
        (sfx / "Drums" / "moved_src.wav").write_bytes(src_moved.read_bytes())
        src_moved.unlink()
        store.apply_file_renames_db([(id_other, "Drums/moved_src.wav", "moved_src.wav")])
        with pytest.raises(ValueError, match="不一致|拒绝撤销"):
            undo_rename_batch(store, b_move.batch_id)
    finally:
        store.close()


def test_mp3_apev2_tail_orders_and_pure_apev2_baseline_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mutagen.apev2 import APEv2

    sfx = tmp_path / "mp3_ape"
    sfx.mkdir(parents=True)

    # Generate valid APEv2 tag bytes with mutagen on a scratch file.
    scratch_ape = tmp_path / "_ape_template.bin"
    scratch_ape.write_bytes(b"")
    ape_obj = APEv2()
    ape_obj["Title"] = "ApeTrackTitle"
    ape_obj["Comment"] = "ApeTrackComment"
    ape_obj.save(str(scratch_ape))
    ape_bytes = scratch_ape.read_bytes()
    assert len(ape_bytes) >= 32 and ape_bytes[-32:-24] == b"APETAGEX"

    audio_frames = _make_mp3_frames(6)
    v1_footer = _make_id3v1_footer(
        title="V1Title", artist="V1Artist", album="V1Album", year="2024", comment="V1Comment"
    )
    expected_audio_hash = writer_mod.hashlib.sha256(audio_frames).hexdigest()

    # Layout 1: [Audio][ID3v1][APEv2]
    mp3_v1_ape = sfx / "v1_then_ape.mp3"
    orig_v1_ape = audio_frames + v1_footer + ape_bytes
    mp3_v1_ape.write_bytes(orig_v1_ape)

    # Layout 2: [Audio][APEv2][ID3v1]
    mp3_ape_v1 = sfx / "ape_then_v1.mp3"
    orig_ape_v1 = audio_frames + ape_bytes + v1_footer
    mp3_ape_v1.write_bytes(orig_ape_v1)

    # Layout 3: Pure [Audio][APEv2] (no ID3v2, no ID3v1)
    mp3_pure_ape = sfx / "pure_ape.mp3"
    orig_pure_ape = audio_frames + ape_bytes
    mp3_pure_ape.write_bytes(orig_pure_ape)

    # Verify tail detection, audio hash, and _mp3_has_real_tags for all 3 layouts.
    for path, expect_v1 in (
        (mp3_v1_ape, True),
        (mp3_ape_v1, True),
        (mp3_pure_ape, False),
    ):
        with path.open("rb") as fh:
            has_v1, audio_end = writer_mod._detect_mp3_tail(fh, 0, path.stat().st_size)
        assert has_v1 is expect_v1
        assert audio_end == len(audio_frames)
        assert hash_mp3_audio_frames(path) == expected_audio_hash
        assert writer_mod._mp3_has_real_tags(path) is True

    # Verify _read_disk_metadata_snapshot does NOT short-circuit pure APEv2 MP3 to empty!
    reader_calls: list[Path] = []
    real_non_wav_reader = writer_mod._read_non_wav_tags

    def _spy_non_wav(p: Path):
        reader_calls.append(p)
        if p == mp3_pure_ape:
            return "ApeTrackComment", "", [("embedded:tag:COMMENT", "ApeTrackComment")]
        return real_non_wav_reader(p)

    monkeypatch.setattr(writer_mod, "_read_non_wav_tags", _spy_non_wav)
    _bj, _ij, pure_emb = writer_mod._read_disk_metadata_snapshot(mp3_pure_ape, "mp3")
    monkeypatch.setattr(writer_mod, "_read_non_wav_tags", real_non_wav_reader)
    assert reader_calls == [mp3_pure_ape]
    assert pure_emb == [("embedded:tag:COMMENT", "ApeTrackComment")]

    # Execute write-back & undo across all 3 APEv2 layouts; verify audio & APEv2 untouched.
    db_path = tmp_path / "mp3_ape.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}

        store.update_file_metadata(recs["v1_then_ape.mp3"].id, {"cat_id": "UIClick"})
        store.update_file_metadata(recs["ape_then_v1.mp3"].id, {"cat_id": "UIButton"})
        store.update_file_metadata(recs["pure_ape.mp3"].id, {"fx_name": "ApeNamed"})

        res = execute_write_back(store)
        assert res.status == "committed"
        assert len(res.succeeded) == 3

        # Layout 1: [ID3v2][Audio][ID3v1][APEv2] -> trailing APEv2 & ID3v1 & audio intact!
        assert hash_mp3_audio_frames(mp3_v1_ape) == expected_audio_hash
        raw_1 = mp3_v1_ape.read_bytes()
        assert raw_1.endswith(ape_bytes)
        assert raw_1[-(len(ape_bytes) + 128) : -len(ape_bytes)] == v1_footer
        id3_1 = ID3(str(mp3_v1_ape))
        assert str(id3_1["TIT2"]) == "V1Title"
        assert str(id3_1["TXXX:CATID"]) == "UIClick"

        # Layout 2: [ID3v2][Audio][APEv2][ID3v1] -> APEv2 before ID3v1 & audio intact!
        assert hash_mp3_audio_frames(mp3_ape_v1) == expected_audio_hash
        raw_2 = mp3_ape_v1.read_bytes()
        assert raw_2[-128:] == v1_footer
        assert raw_2[-(128 + len(ape_bytes)) : -128] == ape_bytes

        # Layout 3: [ID3v2][Audio][APEv2] -> trailing APEv2 & audio intact!
        assert hash_mp3_audio_frames(mp3_pure_ape) == expected_audio_hash
        assert mp3_pure_ape.read_bytes().endswith(ape_bytes)
        assert str(ID3(str(mp3_pure_ape))["TIT2"]) == "ApeNamed"

        # Undo restores all 3 MP3 files 100% bit-for-bit!
        undo_res = undo_write_batch(store, res.batch_id)
        assert undo_res.status == "reverted"
        assert mp3_v1_ape.read_bytes() == orig_v1_ape
        assert mp3_ape_v1.read_bytes() == orig_ape_v1
        assert mp3_pure_ape.read_bytes() == orig_pure_ape
    finally:
        store.close()



