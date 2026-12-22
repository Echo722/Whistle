"""R5b AI metadata enrichment: CLAP2 zero-shot UCS classification, descriptions, and CN<->EN translation."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.ai.indexer import decode_audio_windows_mono
from audiosearch.ai.search_engine import AiSearchEngine
from audiosearch.ai.vector_store import LibraryVectorIndex
from audiosearch.library.store import LibraryStore, safe_path_exists
from audiosearch.library.ucs import UCS_CATALOG, UcsEntry, parse_ucs_filename
from audiosearch.retrieval.query.interpret import _TERM_MAP, _tokenize

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NOISE_WORDS = frozenset({"wav", "mp3", "flac", "ogg", "opus", "aif", "aiff", "sfx", "audio"})

# Curated unambiguous English -> Chinese sound-design vocabulary (avoids broken word splits).
_CURATED_EN_TO_ZH: dict[str, str] = {
    "air": "气流",
    "alarm": "警报",
    "ambience": "环境氛围",
    "bell": "钟铃",
    "big": "大型",
    "bird": "鸟鸣",
    "blast": "爆破",
    "boom": "低频重击",
    "break": "碎裂",
    "breath": "呼吸",
    "bright": "清脆",
    "bubble": "气泡",
    "burst": "爆发",
    "button": "按钮",
    "car": "汽车",
    "cast": "施法",
    "casting": "施法",
    "chime": "铃声",
    "click": "点击",
    "close": "关闭",
    "closing": "关闭",
    "coin": "金币",
    "crash": "撞毁",
    "creak": "吱呀",
    "crisp": "清脆",
    "crowd": "人群",
    "crystal": "水晶",
    "dark": "黑暗",
    "deep": "低沉",
    "door": "门",
    "doorbell": "门铃",
    "drop": "水滴",
    "drum": "鼓声",
    "echo": "回声",
    "electric": "电流",
    "energy": "能量",
    "engine": "引擎",
    "explosion": "爆炸",
    "fast": "快速",
    "fire": "火焰",
    "flame": "火焰",
    "footsteps": "脚步声",
    "forest": "森林",
    "glass": "玻璃",
    "growl": "低吼",
    "gun": "枪声",
    "hall": "大厅",
    "hard": "重",
    "heavy": "沉重",
    "hit": "撞击",
    "ice": "冰",
    "impact": "冲击",
    "knock": "敲击",
    "large": "大型",
    "laser": "激光",
    "light": "轻",
    "loop": "循环",
    "loud": "响亮",
    "magic": "魔法",
    "metal": "金属",
    "monster": "怪物",
    "open": "开启",
    "opening": "开启",
    "pass": "掠过",
    "punch": "拳击",
    "rain": "雨声",
    "ring": "鸣响",
    "roar": "咆哮",
    "robot": "机器人",
    "rock": "岩石",
    "room": "室内",
    "rumble": "轰鸣",
    "scream": "尖叫",
    "shatter": "碎裂",
    "slam": "重关",
    "slamming": "重关",
    "slash": "挥砍",
    "slow": "缓慢",
    "small": "小型",
    "snow": "雪",
    "soft": "柔和",
    "spark": "火花",
    "sparks": "火花",
    "spell": "法术",
    "splash": "水花",
    "stone": "石头",
    "sword": "剑",
    "through": "穿过",
    "thunder": "雷鸣",
    "voice": "人声",
    "water": "水流",
    "weapon": "武器",
    "whoosh": "呼啸",
    "wind": "风声",
    "wood": "木头",
    "wooden": "木质",
}

# UCS subcategories whose standalone word is ambiguous without its parent category.
_GENERIC_UCS_SUBCATEGORIES: frozenset[str] = frozenset(
    {
        "misc",
        "big",
        "light",
        "heavy",
        "fast",
        "slow",
        "distant",
        "realistic",
        "automatic",
        "door",
        "wood",
        "metal",
        "glass",
        "water",
        "fire",
        "ice",
        "voice",
        "energy",
        "weapon",
        "impact",
        "break",
        "burst",
        "fall",
        "hit",
        "pop",
        "click",
        "ring",
        "creak",
        "scrape",
        "blow",
        "hiss",
        "drop",
        "flow",
        "splash",
        "waves",
        "gust",
    }
)

_CN_NEGATION_TO_EN: dict[str, str] = {
    "不是": "not",
    "不要": "without",
    "不要的": "without",
    "不需要": "without",
    "不带": "without",
    "不含": "without",
    "没有": "without",
    "排除": "without",
    "去掉": "without",
    "别": "without",
    "别放": "without",
    "别加": "without",
    "别带": "without",
    "别用": "without",
}


def _build_en_to_zh_map() -> dict[str, str]:
    en_zh: dict[str, str] = dict(_CURATED_EN_TO_ZH)
    # Seed exact full-phrase / single-word terms from _TERM_MAP (never split multi-word phrases).
    for zh, en in sorted(_TERM_MAP.items(), key=lambda kv: (len(kv[1]), len(kv[0]))):
        en_cf = en.strip().casefold()
        if en_cf and len(en_cf.split()) <= 2 and en_cf not in en_zh:
            en_zh[en_cf] = zh
    for entry in UCS_CATALOG:
        cat_cf = entry.category.strip().casefold()
        sub_cf = entry.subcategory.strip().casefold()
        if cat_cf:
            en_zh.setdefault(cat_cf, entry.category_zh)
        if sub_cf and sub_cf not in _GENERIC_UCS_SUBCATEGORIES:
            en_zh.setdefault(sub_cf, entry.subcategory_zh)
    return en_zh


_EN_TO_ZH_MAP = _build_en_to_zh_map()


def _tokenize_english_stem(text: str) -> list[str]:
    spaced = _CAMEL_SPLIT_RE.sub(" ", text.replace("_", " ").replace("-", " "))
    raw_tokens = [tok.strip(" ,.;:!?()[]{}") for tok in spaced.split()]
    out: list[str] = []
    for tok in raw_tokens:
        if not tok or tok.isdigit() or tok.casefold() in _NOISE_WORDS:
            continue
        out.append(tok)
    return out


def translate_sound_text(text: str, target_lang: str) -> str:
    """Offline bilingual sound-design translator (``'zh'`` or ``'en'``)."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    lang = target_lang.strip().lower()
    if lang == "en":
        if not _CJK_RE.search(cleaned):
            return cleaned
        parts: list[str] = []
        for atom in _tokenize(cleaned):
            if atom.kind == "term":
                parts.append(atom.value)
            elif atom.kind == "english":
                parts.append(atom.raw)
            elif atom.kind == "negation":
                en_neg = _CN_NEGATION_TO_EN.get(atom.cue or atom.raw, atom.raw)
                parts.append(en_neg)
            elif atom.kind == "only":
                parts.append("only")
            elif atom.kind == "unknown":
                parts.append(atom.raw)
            # Drop fillers / separators / boundaries cleanly.
        return " ".join(" ".join(parts).split())

    if lang == "zh":
        tokens = _tokenize_english_stem(cleaned)
        if not tokens:
            return cleaned
        mapped: list[str] = []
        i = 0
        while i < len(tokens):
            hit = None
            if i + 1 < len(tokens):
                pair_cf = f"{tokens[i]} {tokens[i + 1]}".casefold()
                if pair_cf in _EN_TO_ZH_MAP:
                    hit = _EN_TO_ZH_MAP[pair_cf]
                    i += 2
            if hit is None:
                tok_cf = tokens[i].casefold()
                hit = _EN_TO_ZH_MAP.get(tok_cf, tokens[i])
                i += 1
            if hit not in mapped:
                mapped.append(hit)
        return " ".join(mapped)

    return cleaned


def _ucs_prompt(entry: UcsEntry) -> str:
    syns = ", ".join(entry.synonyms)
    base = f"A sound effect of {entry.category.lower()} {entry.subcategory.lower()}"
    return f"{base}, {syns}." if syns else f"{base}."


@dataclass(frozen=True, slots=True)
class UcsSuggestion:
    entry: UcsEntry
    score: float


@dataclass(frozen=True, slots=True)
class AiMetadataSuggestion:
    file_id: int
    filename: str
    current_fields: dict[str, str]
    suggested_fields: dict[str, str]
    top_ucs: tuple[UcsSuggestion, ...]
    zh_description: str
    en_description: str
    confidence: float
    note: str


class AiMetadataEnricher:
    """CLAP2 zero-shot UCS classifier, description synthesizer, and CN/EN translator."""

    def __init__(
        self,
        store: LibraryStore,
        index: LibraryVectorIndex | None = None,
        engine: AiSearchEngine | None = None,
    ) -> None:
        self.store = store
        self.index = index
        self.engine = engine
        self._ucs_entries: tuple[UcsEntry, ...] = UCS_CATALOG
        self._ucs_matrix: np.ndarray | None = None

    def _engine_slot(self):
        assert self.engine is not None
        if hasattr(self.engine, "inference_slot"):
            return self.engine.inference_slot()
        return self.engine._lock  # noqa: SLF001

    def _ensure_ucs_matrix(self) -> np.ndarray | None:
        if self._ucs_matrix is not None:
            return self._ucs_matrix
        if self.engine is None:
            return None
        prompts = [_ucs_prompt(entry) for entry in self._ucs_entries]
        with self._engine_slot():
            enc = self.engine._get_audio_encoder()  # noqa: SLF001
            raw = enc.encode_texts(prompts)
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(self._ucs_entries):
            return None
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        self._ucs_matrix = (arr / norms).astype(np.float32)
        return self._ucs_matrix

    def _get_file_audio_vector(self, file_id: int, rec: Any) -> tuple[np.ndarray | None, str]:
        getter = (
            getattr(self.index, "get_file_audio_vector", None)
            if self.index is not None
            else None
        )
        if callable(getter):
            vec = getter(file_id)
            if vec is not None:
                norm = float(np.linalg.norm(vec))
                return (vec / norm if norm > 1e-12 else vec).astype(np.float32), "indexed"
        if self.engine is not None and rec.is_available and safe_path_exists(rec.full_path):
            win = (0.0, min(10.0, max(0.25, float(rec.duration_sec or 1.0))))
            segs, sr = decode_audio_windows_mono(rec.full_path, [win])
            if not segs:
                return None, "unavailable"
            with self._engine_slot():
                enc = self.engine._get_audio_encoder()  # noqa: SLF001
                raw = enc.encode_audio_items([(segs[0], sr)], batch_size=1)[0]
            arr = np.asarray(raw, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr))
            return (arr / norm if norm > 1e-12 else arr).astype(np.float32), "encoded"
        return None, "unavailable"

    def _rank_ucs_by_audio(self, vec: np.ndarray, top_k: int = 3) -> list[UcsSuggestion]:
        mat = self._ensure_ucs_matrix()
        if mat is None or mat.shape[1] != vec.shape[0]:
            return []
        scores = mat @ vec
        order = np.argsort(-scores)[:top_k]
        return [
            UcsSuggestion(entry=self._ucs_entries[int(idx)], score=float(scores[int(idx)]))
            for idx in order
        ]

    @staticmethod
    def _stem_variants(word: str) -> set[str]:
        cf = word.strip().casefold()
        if not cf:
            return set()
        out = {cf}
        if len(cf) >= 4 and cf.endswith("es") and not cf.endswith(("ses", "xes", "zes")):
            out.add(cf[:-1])
        if len(cf) >= 4 and cf.endswith("s") and not cf.endswith("ss"):
            out.add(cf[:-1])
        return out

    @classmethod
    def _rank_ucs_by_filename(cls, filename: str, top_k: int = 3) -> list[UcsSuggestion]:
        parsed = parse_ucs_filename(filename)
        if parsed.matched and parsed.entry is not None:
            return [UcsSuggestion(entry=parsed.entry, score=0.95)]
        tok_list = [tok.casefold() for tok in _tokenize_english_stem(Path(filename).stem)]
        if not tok_list:
            return []
        token_forms: set[str] = set()
        for t in tok_list:
            token_forms.update(cls._stem_variants(t))
        stem_joined = " ".join(tok_list)

        scored: list[tuple[int, int, int, str, UcsEntry]] = []
        for entry in UCS_CATALOG:
            score = 0
            hits = 0
            cid_cf = entry.cat_id.casefold()
            if cid_cf in token_forms:
                score += 100
                hits += 1

            cat_forms: set[str] = set()
            for w in entry.category.split():
                cat_forms.update(cls._stem_variants(w))
            cat_hit = bool(token_forms & cat_forms)
            if cat_hit:
                score += 20
                hits += len(token_forms & cat_forms)

            sub_forms: set[str] = set()
            for w in entry.subcategory.split():
                sub_forms.update(cls._stem_variants(w))
            sub_hit = bool(token_forms & sub_forms)
            if sub_hit:
                score += 12 if cat_hit else 6
                hits += len(token_forms & sub_forms)

            syn_tokens: set[str] = set()
            phrase_bonus = 0
            for syn in entry.synonyms:
                syn_cf = syn.strip().casefold()
                if " " in syn_cf and syn_cf in stem_joined:
                    phrase_bonus += 10
                for w in syn_cf.split():
                    syn_tokens.update(cls._stem_variants(w))
            syn_overlap = len(token_forms & syn_tokens)
            if syn_overlap > 0 or phrase_bonus > 0:
                score += phrase_bonus + syn_overlap * 4
                hits += syn_overlap

            if score > 0:
                # Within matched category without a specific subcategory hit, prefer MISC.
                is_misc_pref = 1 if (cat_hit and not sub_hit and entry.subcategory == "MISC") else 0
                scored.append((score, is_misc_pref, hits, entry.cat_id, entry))

        scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        return [
            UcsSuggestion(entry=entry, score=min(0.85, 0.35 + 0.15 * max(1, hits)))
            for _score, _misc, hits, _cid, entry in scored[:top_k]
        ]

    def enrich_file(
        self,
        file_id: int,
        *,
        fill_ucs: bool = True,
        fill_desc: bool = True,
        translate_mode: str = "none",  # "none" | "zh" | "en"
        only_empty: bool = True,
    ) -> AiMetadataSuggestion:
        """Analyze one file via CLAP2 (or filename heuristic fallback) and propose metadata."""
        fid = int(file_id)
        rec = self.store.get_file(fid)
        if rec is None:
            return AiMetadataSuggestion(fid, f"#{fid}", {}, {}, (), "", "", 0.0, "文件记录不存在")

        canon_raw = self.store.get_canonical_metadata(fid)
        current = {k: v for k, (v, _s, _d) in canon_raw.items()}

        top_ucs: list[UcsSuggestion] = []
        note_parts: list[str] = []
        audio_vec: np.ndarray | None = None
        vec_source = "unavailable"
        try:
            audio_vec, vec_source = self._get_file_audio_vector(fid, rec)
        except Exception as exc:
            note_parts.append(f"声波提取降级：{exc}")

        if audio_vec is not None:
            try:
                top_ucs = self._rank_ucs_by_audio(audio_vec, top_k=3)
                if top_ucs:
                    note_parts.append(
                        "CLAP2 声波零样本分类" if vec_source == "indexed" else "CLAP2 即时声波分类"
                    )
            except Exception as exc:
                note_parts.append(f"CLAP2 分类降级：{exc}")

        if not top_ucs:
            top_ucs = self._rank_ucs_by_filename(rec.filename, top_k=3)
            if top_ucs:
                note_parts.append("文件名关键词启发式匹配")
            else:
                note_parts.append("未命中明确声波/文件名分类")

        best = top_ucs[0] if top_ucs else None
        confidence = max(0.0, float(best.score)) if best is not None else 0.0

        suggested: dict[str, str] = {}
        if fill_ucs and best is not None:
            for key, val in (
                ("cat_id", best.entry.cat_id),
                ("category", best.entry.category),
                ("subcategory", best.entry.subcategory),
            ):
                if not only_empty or not current.get(key, "").strip():
                    suggested[key] = val

        stem_tokens = _tokenize_english_stem(Path(rec.filename).stem)
        stem_phrase = " ".join(stem_tokens)

        current_desc = current.get("description", "").strip()
        en_desc = current_desc
        if not en_desc:
            if best is not None and stem_phrase:
                en_desc = f"{best.entry.category.title()} {best.entry.subcategory.title()} - {stem_phrase}"
            elif best is not None:
                en_desc = f"{best.entry.category.title()} {best.entry.subcategory.title()}"
            else:
                en_desc = stem_phrase
        elif _CJK_RE.search(en_desc):
            en_desc = translate_sound_text(en_desc, "en")

        zh_desc = (
            f"{best.entry.category_zh}/{best.entry.subcategory_zh}："
            f"{translate_sound_text(stem_phrase, 'zh')}"
            if best is not None and stem_phrase
            else (
                f"{best.entry.category_zh}/{best.entry.subcategory_zh}"
                if best is not None
                else translate_sound_text(en_desc, "zh")
            )
        )

        if fill_desc:
            if translate_mode == "zh":
                proposed_desc = (
                    translate_sound_text(current_desc, "zh") if current_desc else zh_desc
                )
            elif translate_mode == "en":
                proposed_desc = (
                    translate_sound_text(current_desc, "en") if current_desc else en_desc
                )
            else:
                proposed_desc = (
                    f"{best.entry.category_zh}/{best.entry.subcategory_zh} ({en_desc})"
                    if best is not None and en_desc
                    else (zh_desc or en_desc)
                )

            proposed_clean = proposed_desc.strip()
            if (
                proposed_clean
                and proposed_clean != current_desc
                and (not only_empty or not current_desc)
            ):
                suggested["description"] = proposed_clean

            kw_parts: list[str] = []
            if best is not None:
                kw_parts.extend(
                    [
                        best.entry.category_zh,
                        best.entry.subcategory_zh,
                        best.entry.category.lower(),
                        best.entry.subcategory.lower(),
                    ]
                )
                for syn in best.entry.synonyms[:2]:
                    kw_parts.extend(syn.split()[:3])
            kw_parts.extend(t.lower() for t in stem_tokens[:4])
            kw_text = ", ".join(dict.fromkeys(p for p in kw_parts if p))
            if kw_text and (not only_empty or not current.get("keywords", "").strip()):
                suggested["keywords"] = kw_text

            if not current.get("fx_name", "").strip() and stem_phrase:
                suggested["fx_name"] = stem_phrase

        return AiMetadataSuggestion(
            file_id=fid,
            filename=rec.filename,
            current_fields=current,
            suggested_fields=suggested,
            top_ucs=tuple(top_ucs),
            zh_description=zh_desc,
            en_description=en_desc,
            confidence=confidence,
            note=" · ".join(note_parts),
        )

    def enrich_files(
        self,
        file_ids: list[int],
        *,
        fill_ucs: bool = True,
        fill_desc: bool = True,
        translate_mode: str = "none",
        only_empty: bool = True,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> list[AiMetadataSuggestion]:
        unique_ids = list(dict.fromkeys(int(x) for x in file_ids))
        total = len(unique_ids)
        out: list[AiMetadataSuggestion] = []
        for idx, fid in enumerate(unique_ids, start=1):
            sug = self.enrich_file(
                fid,
                fill_ucs=fill_ucs,
                fill_desc=fill_desc,
                translate_mode=translate_mode,
                only_empty=only_empty,
            )
            out.append(sug)
            if on_progress is not None:
                on_progress(idx, total, sug.filename)
        return out


__all__ = [
    "AiMetadataEnricher",
    "AiMetadataSuggestion",
    "UcsSuggestion",
    "translate_sound_text",
]
