"""Behavioral tests for R3 UCS query rules, full-sentence prompts, and fusion ranking."""

from __future__ import annotations

import math
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from audiosearch.ai.query_rules import analyze_ai_query, build_clap2_prompt
from audiosearch.ai.search_engine import AiSearchEngine
from audiosearch.ai.vector_store import LibraryVectorIndex
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore, QueryFilter


@pytest.mark.parametrize(
    ("query", "expected_tokens"),
    [
        ("清脆的金币拾取或星星奖励音效", ["coin", "star", "pickup"]),
        ("火焰呼啸掠过", ["flame", "whoosh", "flyby"]),
        ("火焰持续燃烧噼啪声", ["flame", "burning", "crackling"]),
        ("重金属武器挥砍碰撞", ["heavy metal", "weapon", "sword slash"]),
        ("科幻激光枪射击", ["sci-fi", "laser gun", "shooting"]),
        ("巨大的爆炸冲击波", ["explosion", "shockwave"]),
        ("怪物低吼咆哮", ["monster", "growl", "roar"]),
        ("复古8位像素游戏跳跃升级", ["retro", "eight-bit", "jump"]),
        ("机械机器人运转变形", ["mechanical", "robot", "transform"]),
        ("电流噼啪放电魔法", ["electric", "crackling", "magic"]),
    ],
)
def test_benchmark_chinese_queries_cover_ucs_terms(query, expected_tokens):
    plan = analyze_ai_query(query)
    assert plan.is_chinese is True
    assert plan.translation_coverage == 1.0
    assert plan.text_weight == 1.0
    assert plan.audio_weight == 1.0
    assert plan.audio_prompt.endswith(".")
    lowered = plan.audio_prompt.casefold()
    for tok in expected_tokens:
        assert tok in lowered


def test_dynamic_weighting_and_hard_exclusions():
    untranslated = analyze_ai_query("彻底未收录的拟音词测试")
    assert untranslated.translation_coverage == 0.0
    assert untranslated.text_weight == 1.5
    assert untranslated.audio_weight == 0.25
    assert untranslated.audio_prompt == ""

    partial = analyze_ai_query("火焰呼啸 稀奇古怪")
    assert 0.25 <= partial.translation_coverage < 0.85
    assert partial.text_weight == 1.25
    assert partial.audio_weight == 0.75

    me_excl = analyze_ai_query("火焰呼啸 -爆炸 -dragon")
    assert "火焰呼啸" in me_excl.positive_text_query
    assert "explosion" in me_excl.hard_exclusions
    assert "爆炸" in me_excl.hard_exclusions
    assert "dragon" in me_excl.hard_exclusions
    assert "explosion" not in me_excl.audio_prompt.casefold()

    cn_excl = analyze_ai_query("玻璃碎裂，不要爆炸")
    assert "explosion" in cn_excl.hard_exclusions
    assert "explosion" not in cn_excl.audio_prompt.casefold()

    assert build_clap2_prompt("metal sword hit") == "A clear sound effect of metal sword hit."
    assert (
        build_clap2_prompt("a crisp coin chime sound in a casual game")
        == "A crisp coin chime sound in a casual game."
    )


def _touch_wav(path: Path, seconds: float = 0.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    frames = int(sr * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(frames, dtype="<i2").tobytes())


def _axis(idx: int, weight: float = 1.0) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[idx] = weight
    return v


class _MockDualEncoder:
    """Deterministic query encoder driving specific semantic axes."""

    def load(self) -> None:
        return None

    def encode_queries(self, texts):
        out = []
        for t in texts:
            if "怪" in t or "roar" in t:
                out.append(_axis(0))
            else:
                out.append(_axis(1))
        return np.stack(out, axis=0)

    def encode_texts(self, texts):
        out = []
        for t in texts:
            if "monster" in t.casefold() or "roar" in t.casefold():
                out.append(_axis(10))
            else:
                out.append(_axis(11))
        return np.stack(out, axis=0)

    def encode_audio_items(self, items, *, batch_size=None):
        return np.stack([_axis(10) for _ in items], axis=0)


def test_fusion_compensation_exclusion_long_window_and_find_similar(tmp_path):
    sfx = tmp_path / "sfx"
    _touch_wav(sfx / "PackA" / "Bonus_LargeMonster_2.wav", seconds=0.5)  # no desc!
    _touch_wav(sfx / "PackA" / "Monster_Roar_Explosion.wav", seconds=0.5)  # excluded by -爆炸
    _touch_wav(sfx / "PackB" / "Long_Dungeon_Ambience.wav", seconds=25.0)  # long file >10s
    _touch_wav(sfx / "PackB" / "Unrelated_UI_Click.wav", seconds=0.5)

    db_path = tmp_path / "ai.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    # Give Monster_Roar_Explosion & Long_Dungeon_Ambience descriptions; Bonus_LargeMonster_2 stays empty
    recs = {r.filename: r for r in next(store.iter_files_for_indexing())}
    conn = store._conn()
    with conn:
        conn.execute("UPDATE files SET description = 'Monster roar explosion' WHERE id = ?", (recs["Monster_Roar_Explosion.wav"].id,))
        conn.execute("UPDATE files SET description = 'Dark dungeon ambience monster' WHERE id = ?", (recs["Long_Dungeon_Ambience.wav"].id,))
        conn.execute("UPDATE files SET package = 'PackA' WHERE id IN (?, ?)", (recs["Bonus_LargeMonster_2.wav"].id, recs["Monster_Roar_Explosion.wav"].id))
        conn.execute("UPDATE files SET package = 'PackB' WHERE id IN (?, ?)", (recs["Long_Dungeon_Ambience.wav"].id, recs["Unrelated_UI_Click.wav"].id))

    vec_idx = LibraryVectorIndex(tmp_path / "vectors" / "small", profile="small")
    # Text vectors: PackB Long_Dungeon_Ambience matches axis 0 strongly; Bonus_LargeMonster_2 barely matches (0.30)
    vec_idx.append_text_batch(
        [
            (recs["Bonus_LargeMonster_2.wav"].id, recs["Bonus_LargeMonster_2.wav"].mtime_ns, "sha256:" + "1" * 64),
            (recs["Monster_Roar_Explosion.wav"].id, recs["Monster_Roar_Explosion.wav"].mtime_ns, "sha256:" + "2" * 64),
            (recs["Long_Dungeon_Ambience.wav"].id, recs["Long_Dungeon_Ambience.wav"].mtime_ns, "sha256:" + "3" * 64),
            (recs["Unrelated_UI_Click.wav"].id, recs["Unrelated_UI_Click.wav"].mtime_ns, "sha256:" + "4" * 64),
        ],
        np.stack([
            _axis(0, 0.30) + _axis(2, 0.95),  # weak text (0.30)
            _axis(0, 0.99) + _axis(2, 0.14),  # excluded by -爆炸
            _axis(0, 0.90) + _axis(2, 0.43),  # strong text (0.90)
            _axis(5, 1.0),                    # orthogonal noise (filtered by min_score)
        ]),
    )
    # Audio vectors: Bonus_LargeMonster_2 is top-1 audio (0.95) -> triggers no-desc high-conf compensation!
    # Long_Dungeon_Ambience has window [15, 25) matching 0.85 > [0, 10) matching 0.20
    vec_idx.append_audio_batch(
        [
            (recs["Bonus_LargeMonster_2.wav"].id, recs["Bonus_LargeMonster_2.wav"].mtime_ns),
            (recs["Monster_Roar_Explosion.wav"].id, recs["Monster_Roar_Explosion.wav"].mtime_ns),
            (recs["Long_Dungeon_Ambience.wav"].id, recs["Long_Dungeon_Ambience.wav"].mtime_ns),
            (recs["Unrelated_UI_Click.wav"].id, recs["Unrelated_UI_Click.wav"].mtime_ns),
        ],
        [
            (recs["Bonus_LargeMonster_2.wav"].id, recs["Bonus_LargeMonster_2.wav"].mtime_ns, 0.0, 0.5),
            (recs["Monster_Roar_Explosion.wav"].id, recs["Monster_Roar_Explosion.wav"].mtime_ns, 0.0, 0.5),
            (recs["Long_Dungeon_Ambience.wav"].id, recs["Long_Dungeon_Ambience.wav"].mtime_ns, 0.0, 10.0),
            (recs["Long_Dungeon_Ambience.wav"].id, recs["Long_Dungeon_Ambience.wav"].mtime_ns, 15.0, 25.0),
            (recs["Unrelated_UI_Click.wav"].id, recs["Unrelated_UI_Click.wav"].mtime_ns, 0.0, 0.5),
        ],
        np.stack([
            _axis(10, 0.95) + _axis(12, 0.31),
            _axis(10, 0.99) + _axis(12, 0.10),
            _axis(10, 0.20) + _axis(12, 0.98),
            _axis(10, 0.85) + _axis(12, 0.52),
            _axis(15, 1.0),
        ]),
    )

    mock = _MockDualEncoder()
    engine = AiSearchEngine(store, vec_idx, text_encoder=mock, audio_encoder=mock)
    try:
        resp = engine.search_semantic("怪物低吼咆哮 -爆炸")
        names = [r.filename for r in resp.records]
        assert "Monster_Roar_Explosion.wav" not in names  # hard excluded!
        assert "Unrelated_UI_Click.wav" not in names      # denoised!
        assert names == ["Bonus_LargeMonster_2.wav", "Long_Dungeon_Ambience.wav"]
        assert "声波高置信(无描述)" in resp.hits[0].hit_reason
        assert resp.hits[0].score >= resp.hits[1].score
        assert resp.hits[0].relevance_pct >= resp.hits[1].relevance_pct
        assert resp.hits[1].hit_start_sec == pytest.approx(15.0)
        assert resp.hits[1].hit_end_sec == pytest.approx(25.0)
        assert "0:15-0:25" in resp.hits[1].hit_reason

        # Find Similar from Bonus_LargeMonster_2 (in PackA): excluding same pkg hides PackA, keeps PackB
        sim_all = engine.find_similar_file(
            recs["Bonus_LargeMonster_2.wav"].id,
            exclude_same_folder_or_package=False,
            min_score=0.5,
        )
        assert [r.filename for r in sim_all.records] == [
            "Monster_Roar_Explosion.wav",
            "Long_Dungeon_Ambience.wav",
        ]
        sim_cross = engine.find_similar_file(
            recs["Bonus_LargeMonster_2.wav"].id,
            exclude_same_folder_or_package=True,
            min_score=0.5,
        )
        assert [r.filename for r in sim_cross.records] == ["Long_Dungeon_Ambience.wav"]

        # Range-based Find Similar works directly via audio encoder
        sim_range = engine.find_similar_range(
            recs["Long_Dungeon_Ambience.wav"].id,
            15.0,
            25.0,
            exclude_same_folder_or_package=True,
            min_score=0.5,
        )
        assert sim_range.seed_range == (15.0, 25.0)
        assert "Monster_Roar_Explosion.wav" in [r.filename for r in sim_range.records]
    finally:
        vec_idx.close()
        store.close()


class _CountingConcurrentEncoder:
    def __init__(self) -> None:
        self.text_calls = 0
        self.audio_calls = 0
        self.max_concurrent = 0
        self._active = 0
        self._guard = threading.Lock()

    def load(self) -> None:
        return None

    def _enter(self) -> None:
        with self._guard:
            self._active += 1
            if self._active > self.max_concurrent:
                self.max_concurrent = self._active

    def _leave(self) -> None:
        with self._guard:
            self._active -= 1

    def encode_queries(self, texts):
        self._enter()
        try:
            self.text_calls += 1
            time.sleep(0.02)
            return np.stack([_axis(0) for _ in texts], axis=0)
        finally:
            self._leave()

    def encode_texts(self, texts):
        self._enter()
        try:
            self.audio_calls += 1
            time.sleep(0.02)
            return np.stack([_axis(10) for _ in texts], axis=0)
        finally:
            self._leave()


def test_ai_search_engine_caches_embeddings_short_circuits_empty_scope_and_serializes(tmp_path):
    sfx = tmp_path / "sfx"
    _touch_wav(sfx / "PackA" / "Monster_A.wav", seconds=0.5)
    _touch_wav(sfx / "PackB" / "Monster_B.wav", seconds=0.5)

    db_path = tmp_path / "cache.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    recs = {r.filename: r for r in next(store.iter_files_for_indexing())}

    vec_idx = LibraryVectorIndex(tmp_path / "vectors" / "small", profile="small")
    vec_idx.append_text_batch(
        [
            (recs["Monster_A.wav"].id, recs["Monster_A.wav"].mtime_ns, "sha256:" + "a" * 64),
            (recs["Monster_B.wav"].id, recs["Monster_B.wav"].mtime_ns, "sha256:" + "b" * 64),
        ],
        np.stack([_axis(0), _axis(0)]),
    )
    vec_idx.append_audio_batch(
        [
            (recs["Monster_A.wav"].id, recs["Monster_A.wav"].mtime_ns),
            (recs["Monster_B.wav"].id, recs["Monster_B.wav"].mtime_ns),
        ],
        [
            (recs["Monster_A.wav"].id, recs["Monster_A.wav"].mtime_ns, 0.0, 0.5),
            (recs["Monster_B.wav"].id, recs["Monster_B.wav"].mtime_ns, 0.0, 0.5),
        ],
        np.stack([_axis(10), _axis(10)]),
    )

    enc = _CountingConcurrentEncoder()
    engine = AiSearchEngine(store, vec_idx, text_encoder=enc, audio_encoder=enc)
    try:
        # 1. Empty scope (favorites_only with 0 favorites) short-circuits with 0 encoder calls
        empty_resp = engine.search_semantic("怪物低吼咆哮", filters=QueryFilter(favorites_only=True))
        assert empty_resp.hits == ()
        assert enc.text_calls == 0
        assert enc.audio_calls == 0

        # 2. First real search encodes once; second search across another folder reuses cache
        r1 = engine.search_semantic("怪物低吼咆哮", root_id=root.id, folder_rel_path="PackA")
        assert [r.filename for r in r1.records] == ["Monster_A.wav"]
        assert enc.text_calls == 1
        assert enc.audio_calls == 1

        r2 = engine.search_semantic("怪物低吼咆哮", root_id=root.id, folder_rel_path="PackB")
        assert [r.filename for r in r2.records] == ["Monster_B.wav"]
        assert enc.text_calls == 1
        assert enc.audio_calls == 1

        # 3. Concurrent searches serialize encoder access (max_concurrent == 1)
        errors: list[Exception] = []

        def run_q(q_text: str) -> None:
            try:
                engine.search_semantic(q_text)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=run_q, args=("火焰呼啸",))
        t2 = threading.Thread(target=run_q, args=("电流放电",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not errors
        assert enc.max_concurrent == 1
    finally:
        engine.close()
        vec_idx.close()
        store.close()


def test_ai_search_limit_has_more_and_sole_root_scope(tmp_path):
    sfx = tmp_path / "sfx_limits"
    for i in range(6):
        _touch_wav(sfx / f"Monster_Hit_{i:02d}.wav", seconds=0.4)

    db_path = tmp_path / "limits.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    recs = sorted(next(store.iter_files_for_indexing()), key=lambda r: r.id)

    vec_idx = LibraryVectorIndex(tmp_path / "vectors" / "small", profile="small")
    vec_idx.append_text_batch(
        [(r.id, r.mtime_ns, f"sha256:{i:064x}") for i, r in enumerate(recs)],
        np.stack([_axis(0) for _ in recs]),
    )
    vec_idx.append_audio_batch(
        [(r.id, r.mtime_ns) for r in recs],
        [(r.id, r.mtime_ns, 0.0, 0.4) for r in recs],
        np.stack([_axis(10) for _ in recs]),
    )
    mock = _MockDualEncoder()
    engine = AiSearchEngine(store, vec_idx, text_encoder=mock, audio_encoder=mock)
    try:
        # Limited to 3 of 6 -> has_more=True
        resp3 = engine.search_semantic("怪物低吼咆哮", root_id=root.id, limit=3)
        assert len(resp3.records) == 3
        assert resp3.has_more is True
        assert resp3.result_limit == 3

        # Limit 10 >= 6 -> has_more=False, matches global scope
        resp_all = engine.search_semantic("怪物低吼咆哮", root_id=root.id, limit=10)
        resp_global = engine.search_semantic("怪物低吼咆哮", root_id=None, limit=10)
        assert len(resp_all.records) == 6
        assert resp_all.has_more is False
        assert [r.id for r in resp_all.records] == [r.id for r in resp_global.records]
    finally:
        engine.close()
        vec_idx.close()
        store.close()


def _unit_pair(idx_a: int, sim: float, idx_b: int) -> np.ndarray:
    """Return a unit-norm vector with exact dot product ``sim`` along ``idx_a``."""
    v = np.zeros(512, dtype=np.float32)
    v[idx_a] = sim
    v[idx_b] = math.sqrt(max(0.0, 1.0 - sim * sim))
    return v


class _RouterMockEncoder:
    def load(self) -> None:
        return None

    def encode_queries(self, texts):
        out = []
        for t in texts:
            if "whoosh" in t.casefold() or "空气" in t:
                out.append(_axis(0))
            else:
                out.append(_axis(1))
        return np.stack(out, axis=0)

    def encode_texts(self, texts):
        out = []
        for t in texts:
            if "whoosh" in t.casefold() or "air" in t.casefold():
                out.append(_axis(10))
            else:
                out.append(_axis(11))
        return np.stack(out, axis=0)


def test_semantic_relevance_monotonic_and_bounded_no_desc_compensation(tmp_path):
    # Subcase A: partial Chinese query ("空气 whoosh 小 快" -> text_weight=1.25, audio_weight=0.75)
    sfx_a = tmp_path / "sfx_a"
    names_a = [
        "dual_hit.wav",
        "pure_text_best.wav",
        "pure_text_mid.wav",
        "nodesc_audio_top.wav",
        "nodesc_audio_second.wav",
        "desc_audio_only.wav",
    ]
    for name in names_a:
        _touch_wav(sfx_a / name, seconds=0.6)

    db_a = tmp_path / "subcase_a.sqlite3"
    store_a = LibraryStore(db_a)
    root_a = store_a.add_root(sfx_a)
    LibraryScanner(db_a).scan_root(root_a.id)
    recs_a = {r.filename: r for r in next(store_a.iter_files_for_indexing())}
    with store_a._conn() as conn:
        conn.execute(
            "UPDATE files SET description = 'Airy fast whoosh' WHERE id = ?",
            (recs_a["dual_hit.wav"].id,),
        )
        conn.execute(
            "UPDATE files SET description = 'Whoosh Sound Design Airy Fast' WHERE id = ?",
            (recs_a["pure_text_best.wav"].id,),
        )
        conn.execute(
            "UPDATE files SET description = 'Air Swoosh Fast' WHERE id = ?",
            (recs_a["pure_text_mid.wav"].id,),
        )
        conn.execute(
            "UPDATE files SET description = 'Wind gust' WHERE id = ?",
            (recs_a["desc_audio_only.wav"].id,),
        )

    idx_a = LibraryVectorIndex(tmp_path / "vec_a" / "small", profile="small")
    idx_a.append_text_batch(
        [(recs_a[n].id, recs_a[n].mtime_ns, f"sha256:{i:064x}") for i, n in enumerate(names_a)],
        np.stack([
            _unit_pair(0, 0.62, 9),   # dual_hit
            _unit_pair(0, 0.66, 9),   # pure_text_best
            _unit_pair(0, 0.58, 9),   # pure_text_mid
            _axis(9, 1.0),            # nodesc_audio_top (orthogonal text)
            _axis(9, 1.0),            # nodesc_audio_second (orthogonal text)
            _axis(9, 1.0),            # desc_audio_only (orthogonal text)
        ]),
    )
    idx_a.append_audio_batch(
        [(recs_a[n].id, recs_a[n].mtime_ns) for n in names_a],
        [(recs_a[n].id, recs_a[n].mtime_ns, 0.0, 0.6) for n in names_a],
        np.stack([
            _unit_pair(10, 0.285, 19),  # dual_hit
            _axis(19, 1.0),             # pure_text_best (orthogonal audio)
            _axis(19, 1.0),             # pure_text_mid (orthogonal audio)
            _unit_pair(10, 0.31, 19),   # nodesc_audio_top
            _unit_pair(10, 0.275, 19),  # nodesc_audio_second
            _unit_pair(10, 0.29, 19),   # desc_audio_only
        ]),
    )
    enc = _RouterMockEncoder()
    eng_a = AiSearchEngine(store_a, idx_a, text_encoder=enc, audio_encoder=enc)
    try:
        resp_a = eng_a.search_semantic("空气 whoosh 小 快")
        scores_a = [h.score for h in resp_a.hits]
        pcts_a = [h.relevance_pct for h in resp_a.hits]
        assert scores_a == sorted(scores_a, reverse=True)
        assert pcts_a == sorted(pcts_a, reverse=True)

        by_name_a = {r.filename: (i, h) for i, (r, h) in enumerate(zip(resp_a.records, resp_a.hits))}
        assert by_name_a["dual_hit.wav"][0] == 0
        assert "文本+声波" in by_name_a["dual_hit.wav"][1].hit_reason
        assert by_name_a["pure_text_best.wav"][0] < by_name_a["nodesc_audio_top.wav"][0]
        assert "声波高置信(无描述)" in by_name_a["nodesc_audio_top.wav"][1].hit_reason
        assert by_name_a["nodesc_audio_top.wav"][0] < by_name_a["desc_audio_only.wav"][0]
    finally:
        eng_a.close()
        idx_a.close()
        store_a.close()

    # Subcase B: full-coverage query ("怪物低吼咆哮") - no double-dipping above #1/#1 dual hit
    sfx_b = tmp_path / "sfx_b"
    for name in ("dual_top1.wav", "nodesc_weak_text.wav"):
        _touch_wav(sfx_b / name, seconds=0.6)
    db_b = tmp_path / "subcase_b.sqlite3"
    store_b = LibraryStore(db_b)
    root_b = store_b.add_root(sfx_b)
    LibraryScanner(db_b).scan_root(root_b.id)
    recs_b = {r.filename: r for r in next(store_b.iter_files_for_indexing())}
    with store_b._conn() as conn:
        conn.execute(
            "UPDATE files SET description = 'Monster roar growl' WHERE id = ?",
            (recs_b["dual_top1.wav"].id,),
        )
    idx_b = LibraryVectorIndex(tmp_path / "vec_b" / "small", profile="small")
    idx_b.append_text_batch(
        [
            (recs_b["dual_top1.wav"].id, recs_b["dual_top1.wav"].mtime_ns, "sha256:" + "1" * 64),
            (recs_b["nodesc_weak_text.wav"].id, recs_b["nodesc_weak_text.wav"].mtime_ns, "sha256:" + "2" * 64),
        ],
        np.stack([_unit_pair(1, 0.95, 9), _unit_pair(1, 0.30, 9)]),
    )
    idx_b.append_audio_batch(
        [
            (recs_b["dual_top1.wav"].id, recs_b["dual_top1.wav"].mtime_ns),
            (recs_b["nodesc_weak_text.wav"].id, recs_b["nodesc_weak_text.wav"].mtime_ns),
        ],
        [
            (recs_b["dual_top1.wav"].id, recs_b["dual_top1.wav"].mtime_ns, 0.0, 0.6),
            (recs_b["nodesc_weak_text.wav"].id, recs_b["nodesc_weak_text.wav"].mtime_ns, 0.0, 0.6),
        ],
        np.stack([_unit_pair(11, 0.95, 19), _unit_pair(11, 0.90, 19)]),
    )
    eng_b = AiSearchEngine(store_b, idx_b, text_encoder=enc, audio_encoder=enc)
    try:
        resp_b = eng_b.search_semantic("怪物低吼咆哮")
        assert [r.filename for r in resp_b.records] == ["dual_top1.wav", "nodesc_weak_text.wav"]
        assert resp_b.hits[0].score > resp_b.hits[1].score
        assert resp_b.hits[0].relevance_pct >= resp_b.hits[1].relevance_pct
    finally:
        eng_b.close()
        idx_b.close()
        store_b.close()

    # Subcase C: single-route normalization when audio index is empty
    sfx_c = tmp_path / "sfx_c"
    _touch_wav(sfx_c / "text_only.wav", seconds=0.5)
    db_c = tmp_path / "subcase_c.sqlite3"
    store_c = LibraryStore(db_c)
    root_c = store_c.add_root(sfx_c)
    LibraryScanner(db_c).scan_root(root_c.id)
    rec_c = next(store_c.iter_files_for_indexing())[0]
    idx_c = LibraryVectorIndex(tmp_path / "vec_c" / "small", profile="small")
    idx_c.append_text_batch(
        [(rec_c.id, rec_c.mtime_ns, "sha256:" + "c" * 64)],
        np.stack([_unit_pair(1, 0.70, 9)]),
    )
    eng_c = AiSearchEngine(store_c, idx_c, text_encoder=enc, audio_encoder=enc)
    try:
        resp_c = eng_c.search_semantic("怪物低吼咆哮")
        assert len(resp_c.hits) == 1
        assert resp_c.hits[0].relevance_pct >= 95
    finally:
        eng_c.close()
        idx_c.close()
        store_c.close()

    # Subcase D: audio-only index (cov.text_files == 0) does NOT trigger missing-description compensation
    sfx_d = tmp_path / "sfx_d"
    _touch_wav(sfx_d / "described_higher.wav", seconds=0.5)
    _touch_wav(sfx_d / "nodesc_lower.wav", seconds=0.5)
    db_d = tmp_path / "subcase_d.sqlite3"
    store_d = LibraryStore(db_d)
    root_d = store_d.add_root(sfx_d)
    LibraryScanner(db_d).scan_root(root_d.id)
    recs_d = {r.filename: r for r in next(store_d.iter_files_for_indexing())}
    with store_d._conn() as conn:
        conn.execute(
            "UPDATE files SET description = 'Monster roar' WHERE id = ?",
            (recs_d["described_higher.wav"].id,),
        )
    idx_d = LibraryVectorIndex(tmp_path / "vec_d" / "small", profile="small")
    idx_d.append_audio_batch(
        [
            (recs_d["described_higher.wav"].id, recs_d["described_higher.wav"].mtime_ns),
            (recs_d["nodesc_lower.wav"].id, recs_d["nodesc_lower.wav"].mtime_ns),
        ],
        [
            (recs_d["described_higher.wav"].id, recs_d["described_higher.wav"].mtime_ns, 0.0, 0.5),
            (recs_d["nodesc_lower.wav"].id, recs_d["nodesc_lower.wav"].mtime_ns, 0.0, 0.5),
        ],
        np.stack([_unit_pair(11, 0.32, 19), _unit_pair(11, 0.30, 19)]),
    )
    eng_d = AiSearchEngine(store_d, idx_d, text_encoder=enc, audio_encoder=enc)
    try:
        resp_d = eng_d.search_semantic("怪物低吼咆哮")
        assert [r.filename for r in resp_d.records] == ["described_higher.wav", "nodesc_lower.wav"]
        assert all("声波高置信(无描述)" not in h.hit_reason for h in resp_d.hits)
        assert resp_d.hits[0].relevance_pct >= resp_d.hits[1].relevance_pct
    finally:
        eng_d.close()
        idx_d.close()
        store_d.close()


def test_refine_similar_semantic_fusion_and_pure_exclusions(tmp_path):
    sfx = tmp_path / "sfx_sim_refine"
    _touch_wav(sfx / "PackA" / "seed_roar.wav", seconds=0.5)
    _touch_wav(sfx / "PackA" / "Monster_Roar_Explosion.wav", seconds=0.5)
    _touch_wav(sfx / "PackB" / "Long_Dungeon_Ambience.wav", seconds=25.0)
    _touch_wav(sfx / "PackB" / "Bonus_LargeMonster_2.wav", seconds=0.5)
    _touch_wav(sfx / "PackC" / "Outside_Pool_Monster.wav", seconds=0.5)

    db_path = tmp_path / "sim_refine.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    recs = {r.filename: r for r in next(store.iter_files_for_indexing())}
    with store._conn() as conn:
        conn.execute(
            "UPDATE files SET description = 'Monster roar explosion' WHERE id = ?",
            (recs["Monster_Roar_Explosion.wav"].id,),
        )
        conn.execute(
            "UPDATE files SET description = 'Dark dungeon ambience monster' WHERE id = ?",
            (recs["Long_Dungeon_Ambience.wav"].id,),
        )
        conn.execute(
            "UPDATE files SET description = 'Monster roar heavy' WHERE id = ?",
            (recs["Outside_Pool_Monster.wav"].id,),
        )

    vec_idx = LibraryVectorIndex(tmp_path / "vec_sim_refine" / "small", profile="small")
    vec_idx.append_text_batch(
        [
            (recs["seed_roar.wav"].id, recs["seed_roar.wav"].mtime_ns, "sha256:" + "0" * 64),
            (
                recs["Monster_Roar_Explosion.wav"].id,
                recs["Monster_Roar_Explosion.wav"].mtime_ns,
                "sha256:" + "1" * 64,
            ),
            (
                recs["Long_Dungeon_Ambience.wav"].id,
                recs["Long_Dungeon_Ambience.wav"].mtime_ns,
                "sha256:" + "2" * 64,
            ),
            (
                recs["Bonus_LargeMonster_2.wav"].id,
                recs["Bonus_LargeMonster_2.wav"].mtime_ns,
                "sha256:" + "3" * 64,
            ),
            (
                recs["Outside_Pool_Monster.wav"].id,
                recs["Outside_Pool_Monster.wav"].mtime_ns,
                "sha256:" + "4" * 64,
            ),
        ],
        np.stack(
            [
                _axis(0, 0.50),
                _axis(0, 0.99),
                _axis(0, 0.92),
                _axis(0, 0.35),
                _axis(0, 0.99),  # Very strong text match, but OUTSIDE the similar pool!
            ]
        ),
    )
    vec_idx.append_audio_batch(
        [
            (recs["seed_roar.wav"].id, recs["seed_roar.wav"].mtime_ns),
            (recs["Monster_Roar_Explosion.wav"].id, recs["Monster_Roar_Explosion.wav"].mtime_ns),
            (recs["Long_Dungeon_Ambience.wav"].id, recs["Long_Dungeon_Ambience.wav"].mtime_ns),
            (recs["Bonus_LargeMonster_2.wav"].id, recs["Bonus_LargeMonster_2.wav"].mtime_ns),
            (recs["Outside_Pool_Monster.wav"].id, recs["Outside_Pool_Monster.wav"].mtime_ns),
        ],
        [
            (recs["seed_roar.wav"].id, recs["seed_roar.wav"].mtime_ns, 0.0, 0.5),
            (
                recs["Monster_Roar_Explosion.wav"].id,
                recs["Monster_Roar_Explosion.wav"].mtime_ns,
                0.0,
                0.5,
            ),
            (
                recs["Long_Dungeon_Ambience.wav"].id,
                recs["Long_Dungeon_Ambience.wav"].mtime_ns,
                15.0,
                25.0,
            ),
            (
                recs["Bonus_LargeMonster_2.wav"].id,
                recs["Bonus_LargeMonster_2.wav"].mtime_ns,
                0.0,
                0.5,
            ),
            (
                recs["Outside_Pool_Monster.wav"].id,
                recs["Outside_Pool_Monster.wav"].mtime_ns,
                0.0,
                0.5,
            ),
        ],
        np.stack(
            [
                _axis(10, 1.0),
                _axis(10, 0.96) + _axis(12, 0.28),
                _axis(10, 0.80) + _axis(12, 0.60),
                _axis(10, 0.94) + _axis(12, 0.34),
                _axis(15, 1.0),  # Orthogonal audio -> not in seed_roar's similar pool!
            ]
        ),
    )

    mock = _MockDualEncoder()
    engine = AiSearchEngine(store, vec_idx, text_encoder=mock, audio_encoder=mock)
    try:
        base_sim = engine.find_similar_file(recs["seed_roar.wav"].id, min_score=0.60)
        base_names = [r.filename for r in base_sim.records]
        assert "Outside_Pool_Monster.wav" not in base_names
        assert set(base_names) == {
            "Monster_Roar_Explosion.wav",
            "Bonus_LargeMonster_2.wav",
            "Long_Dungeon_Ambience.wav",
        }

        # 1. Positive semantic + exclusion strictly stays inside base_sim and fuses 50/50
        refined = engine.refine_similar_semantic("怪物低吼咆哮 -爆炸", base_resp=base_sim)
        assert refined.mode == "similar_refined"
        refined_names = [r.filename for r in refined.records]
        assert "Outside_Pool_Monster.wav" not in refined_names
        assert "Monster_Roar_Explosion.wav" not in refined_names
        assert set(refined_names) == {"Bonus_LargeMonster_2.wav", "Long_Dungeon_Ambience.wav"}
        assert all(h.hit_reason.startswith("同类 ") for h in refined.hits)
        long_hit = next(h for h in refined.hits if h.file_id == recs["Long_Dungeon_Ambience.wav"].id)
        assert long_hit.hit_start_sec == pytest.approx(15.0)
        assert "0:15-0:25" in long_hit.hit_reason

        # 2. Pure exclusion query inside similar pool works without positive terms
        pure_excl = engine.refine_similar_semantic("-explosion", base_resp=base_sim)
        assert pure_excl.mode == "similar_refined"
        assert [r.filename for r in pure_excl.records] == [
            "Bonus_LargeMonster_2.wav",
            "Long_Dungeon_Ambience.wav",
        ]
    finally:
        engine.close()
        vec_idx.close()
        store.close()
