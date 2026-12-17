"""Text requirement preprocessing, augmentation (Algorithm 1), and quality filtering.

Implements the textual preprocessing pipeline described in Section 3.1.2 of the
Req2Inst manuscript:
  1. Standard TextRank sentence extraction using TF-IDF cosine similarity.
  2. Dependency parsing to extract core functional elements (actions, subjects,
     objects, and constraint modifiers).
  3. Text Data Augmentation Strategy (Algorithm 1): uniform random assignment
     of Random Synonym Replacement (RSR), machine-translation Back Translation
     (BT), and Random Word Swap (RWS) with perturbation ratio r in (0, 1).
  4. Manual three-criterion quality filtering rubric:
     S_total = S_sem + S_ling + S_rel >= 5 (each criterion in {0, 1, 2}).
"""

from __future__ import annotations

import csv
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "shall", "should",
    "that", "the", "this", "to", "was", "were", "will", "with",
})

# Lightweight built-in synonym fallback used when NLTK WordNet corpora are not downloaded.
FALLBACK_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "authenticate": ("verify", "validate"),
    "calculate": ("compute", "determine"),
    "check": ("verify", "inspect"),
    "create": ("generate", "construct"),
    "data": ("information", "records"),
    "delete": ("remove", "erase"),
    "display": ("show", "present"),
    "ensure": ("guarantee", "confirm"),
    "error": ("fault", "failure"),
    "fast": ("rapid", "quick"),
    "file": ("document", "record"),
    "generate": ("produce", "create"),
    "input": ("entry", "submission"),
    "log": ("record", "register"),
    "message": ("notification", "alert"),
    "modify": ("update", "alter"),
    "monitor": ("track", "observe"),
    "output": ("result", "response"),
    "prevent": ("block", "prohibit"),
    "process": ("handle", "execute"),
    "provide": ("supply", "deliver"),
    "record": ("store", "log"),
    "report": ("notify", "summarize"),
    "request": ("query", "submission"),
    "require": ("mandate", "need"),
    "restrict": ("limit", "constrain"),
    "save": ("store", "persist"),
    "search": ("query", "locate"),
    "secure": ("protect", "safeguard"),
    "send": ("transmit", "dispatch"),
    "show": ("display", "render"),
    "store": ("save", "retain"),
    "support": ("enable", "allow"),
    "system": ("application", "platform"),
    "update": ("modify", "refresh"),
    "user": ("operator", "participant"),
    "validate": ("verify", "confirm"),
    "verify": ("validate", "confirm"),
}


def split_sentences(text: str) -> List[str]:
    """Split a requirement text into non-empty sentences."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    return parts or [cleaned]


class TextRankExtractor:
    """Standard TextRank sentence extractor based on TF-IDF cosine similarity."""

    def __init__(self, damping: float = 0.85, max_iter: int = 100, tol: float = 1e-6):
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def _tfidf_matrix(sentences: Sequence[str]) -> np.ndarray:
        tokenized = [[t.lower() for t in TOKEN_RE.findall(s)] for s in sentences]
        vocab: Dict[str, int] = {}
        df: Counter[str] = Counter()
        for toks in tokenized:
            for tok in set(toks):
                df[tok] += 1
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        if not vocab:
            return np.zeros((len(sentences), 1), dtype=np.float64)

        n_docs = len(sentences)
        mat = np.zeros((n_docs, len(vocab)), dtype=np.float64)
        for i, toks in enumerate(tokenized):
            if not toks:
                continue
            tf = Counter(toks)
            total = float(len(toks))
            for tok, cnt in tf.items():
                idf = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
                mat[i, vocab[tok]] = (cnt / total) * idf
        return mat

    @staticmethod
    def _cosine_similarity_matrix(tfidf: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        normed = tfidf / norms
        sim = normed @ normed.T
        np.fill_diagonal(sim, 0.0)
        return np.clip(sim, 0.0, None)

    def score_sentences(self, sentences: Sequence[str]) -> List[float]:
        """Compute TextRank importance scores for each sentence."""
        n = len(sentences)
        if n == 0:
            return []
        if n == 1:
            return [1.0]

        tfidf = self._tfidf_matrix(sentences)
        sim = self._cosine_similarity_matrix(tfidf)
        row_sums = sim.sum(axis=1, keepdims=True)
        # Transition matrix P[j, i] = sim[j, i] / sum_k sim[j, k]
        transition = np.divide(
            sim,
            row_sums,
            out=np.full_like(sim, 1.0 / n),
            where=row_sums > 0.0,
        )

        scores = np.full(n, 1.0 / n, dtype=np.float64)
        for _ in range(self.max_iter):
            updated = (1.0 - self.damping) / n + self.damping * (transition.T @ scores)
            if np.abs(updated - scores).sum() < self.tol:
                scores = updated
                break
            scores = updated
        return [float(x) for x in scores]

    def extract(self, text: str, top_k: int = 3) -> str:
        """Select top-k TextRank sentences while preserving original order."""
        sentences = split_sentences(text)
        if len(sentences) <= max(1, top_k):
            return " ".join(sentences)
        scores = self.score_sentences(sentences)
        ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
        chosen = sorted(ranked[: max(1, top_k)])
        return " ".join(sentences[i] for i in chosen)


class DependencyParser:
    """Syntactic dependency parser extracting core functional elements.

    Uses spaCy (`en_core_web_sm`) when installed and falls back cleanly to a
    deterministic clause/predicate extractor in lightweight offline environments.
    """

    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.spacy_model = spacy_model
        self._nlp = None
        self.backend = "heuristic_fallback"
        try:
            import spacy  # type: ignore

            self._nlp = spacy.load(spacy_model)
            self.backend = f"spacy:{spacy_model}"
        except Exception:
            self._nlp = None

    def parse(self, text: str) -> Dict[str, object]:
        """Extract syntactic relations and core functional elements from text."""
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return {"backend": self.backend, "text": "", "relations": [], "core_elements": []}

        if self._nlp is not None:
            doc = self._nlp(cleaned)
            relations = [
                {
                    "token": tok.text,
                    "lemma": tok.lemma_,
                    "pos": tok.pos_,
                    "dep": tok.dep_,
                    "head": tok.head.text,
                }
                for tok in doc
            ]
            core = [
                f"{tok.head.lemma_}({tok.dep_}:{tok.text})"
                for tok in doc
                if tok.dep_ in {"ROOT", "nsubj", "nsubjpass", "dobj", "obj", "pobj", "xcomp", "ccomp", "advcl"}
            ]
            return {
                "backend": self.backend,
                "text": cleaned,
                "relations": relations,
                "core_elements": core,
            }

        # Deterministic offline fallback when spaCy is unavailable
        sentences = split_sentences(cleaned)
        relations = []
        core = []
        constraint_markers = ("before", "after", "when", "if", "unless", "only", "must", "shall", "without")
        for sent in sentences:
            tokens = TOKEN_RE.findall(sent)
            content = [t for t in tokens if t.lower() not in STOPWORDS]
            if content:
                core.append(" ".join(content[:8]))
            for idx, tok in enumerate(tokens):
                low = tok.lower()
                if low in constraint_markers:
                    relations.append({"token": tok, "dep": "constraint_marker", "position": idx})
        return {
            "backend": self.backend,
            "text": cleaned,
            "relations": relations,
            "core_elements": core,
        }


def _wordnet_synonyms(word: str) -> List[str]:
    """Return candidate English synonyms for `word` via NLTK WordNet or fallback."""
    low = word.lower()
    candidates: List[str] = []
    try:
        from nltk.corpus import wordnet as wn  # type: ignore

        for syn in wn.synsets(low):
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ")
                if name.lower() != low and " " not in name and name.isalpha():
                    candidates.append(name)
    except Exception:
        pass
    if not candidates and low in FALLBACK_SYNONYMS:
        candidates.extend(FALLBACK_SYNONYMS[low])
    # Deduplicate preserving order
    return list(dict.fromkeys(candidates))


def random_synonym_replacement(text: str, ratio: float = 0.15, rng: Optional[random.Random] = None) -> str:
    """RSR: replace a ratio of content words with synonyms."""
    rng = rng or random.Random(42)
    words = text.split()
    if len(words) < 2:
        return text
    eligible = [
        i for i, w in enumerate(words)
        if re.fullmatch(r"[A-Za-z]+", w) and w.lower() not in STOPWORDS
    ]
    if not eligible:
        return text
    n_replace = max(1, int(round(len(eligible) * max(0.0, min(1.0, ratio)))))
    chosen = rng.sample(eligible, min(n_replace, len(eligible)))
    out = list(words)
    for idx in chosen:
        syns = _wordnet_synonyms(out[idx])
        if syns:
            rep = rng.choice(syns)
            if out[idx][0].isupper():
                rep = rep.capitalize()
            out[idx] = rep
    return " ".join(out)


def random_word_swap(text: str, ratio: float = 0.15, rng: Optional[random.Random] = None) -> str:
    """RWS: inject controlled noise via random adjacent/pair word swaps."""
    rng = rng or random.Random(42)
    words = text.split()
    if len(words) < 2:
        return text
    n_swaps = max(1, int(round(len(words) * max(0.0, min(1.0, ratio)) / 2.0)))
    out = list(words)
    for _ in range(n_swaps):
        i = rng.randrange(len(out) - 1)
        out[i], out[i + 1] = out[i + 1], out[i]
    return " ".join(out)


class BackTranslator:
    """Machine-translation-based Back Translation (BT) helper.

    Supports either a user-provided translator callable `fn(text) -> str` or
    local Hugging Face MarianMT pivot models (`en -> pivot -> en`).
    """

    def __init__(
        self,
        translator_fn: Optional[Callable[[str], str]] = None,
        forward_model: str = "Helsinki-NLP/opus-mt-en-de",
        backward_model: str = "Helsinki-NLP/opus-mt-de-en",
    ):
        self.translator_fn = translator_fn
        self.forward_model = forward_model
        self.backward_model = backward_model
        self._fwd = None
        self._bwd = None

    def _load_pipelines(self) -> None:
        if self._fwd is not None and self._bwd is not None:
            return
        from transformers import pipeline  # type: ignore

        self._fwd = pipeline("translation", model=self.forward_model)
        self._bwd = pipeline("translation", model=self.backward_model)

    def translate(self, text: str) -> str:
        if self.translator_fn is not None:
            return self.translator_fn(text)
        self._load_pipelines()
        mid = self._fwd(text, max_length=512)[0]["translation_text"]
        back = self._bwd(mid, max_length=512)[0]["translation_text"]
        return str(back).strip()


class TextDataAugmenter:
    """Implements Algorithm 1 (Text Data Augmentation Strategy) from Section 3.1.2."""

    METHODS: Tuple[str, ...] = ("RSR", "BT", "RWS")

    def __init__(
        self,
        perturbation_ratio: float = 0.15,
        seed: int = 42,
        back_translator: Optional[BackTranslator] = None,
        allow_bt_fallback_to_rsr: bool = False,
    ):
        if not 0.0 < perturbation_ratio < 1.0:
            raise ValueError("perturbation_ratio r must be strictly in (0, 1)")
        self.perturbation_ratio = perturbation_ratio
        self.seed = seed
        self.back_translator = back_translator or BackTranslator()
        self.allow_bt_fallback_to_rsr = allow_bt_fallback_to_rsr

    def augment_sentence(self, sentence: str, method: str, rng: random.Random) -> Tuple[str, str]:
        if method == "RSR":
            return random_synonym_replacement(sentence, self.perturbation_ratio, rng), "RSR"
        if method == "RWS":
            return random_word_swap(sentence, self.perturbation_ratio, rng), "RWS"
        if method == "BT":
            try:
                return self.back_translator.translate(sentence), "BT"
            except Exception:
                if self.allow_bt_fallback_to_rsr:
                    return random_synonym_replacement(sentence, self.perturbation_ratio, rng), "RSR_fallback"
                raise
        raise ValueError(f"Unsupported augmentation method: {method}")

    def augment_dataset(
        self,
        records: Sequence[Dict[str, str]],
        target_size: int,
        text_field: str = "Low_Requirements",
        source_id_field: str = "source_id",
        methods: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, str]]:
        """Execute Algorithm 1 over `records` until reaching `target_size`."""
        rng = random.Random(self.seed)
        active_methods = tuple(methods) if methods is not None else self.METHODS
        for m in active_methods:
            if m not in self.METHODS:
                raise ValueError(f"Unknown augmentation method: {m}")

        result: List[Dict[str, str]] = []
        for idx, rec in enumerate(records):
            row = dict(rec)
            row.setdefault(source_id_field, str(idx))
            row["is_augmented"] = "false"
            row["augmentation_method"] = "original"
            result.append(row)

        num_to_add = target_size - len(records)
        if num_to_add <= 0 or not records:
            return result

        if num_to_add <= len(records):
            sampled = rng.sample(list(records), num_to_add)
        else:
            sampled = [rng.choice(records) for _ in range(num_to_add)]

        for rec in sampled:
            method = rng.choice(active_methods)
            orig_text = rec.get(text_field, "")
            aug_text, used_method = self.augment_sentence(orig_text, method, rng)
            new_row = dict(rec)
            new_row["original_text"] = orig_text
            new_row[text_field] = aug_text
            new_row["is_augmented"] = "true"
            new_row["augmentation_method"] = used_method
            result.append(new_row)
        return result


@dataclass
class QualityRubricRecord:
    """Manual quality evaluation record for an augmented requirement (Section 3.1.2)."""

    source_id: str
    original_text: str
    augmented_text: str
    augmentation_method: str
    s_sem: int
    s_ling: int
    s_rel: int
    notes: str = ""

    def __post_init__(self) -> None:
        for name, val in (("s_sem", self.s_sem), ("s_ling", self.s_ling), ("s_rel", self.s_rel)):
            if val not in (0, 1, 2):
                raise ValueError(f"{name} must be in {{0, 1, 2}}, got {val}")

    @property
    def s_total(self) -> int:
        return self.s_sem + self.s_ling + self.s_rel

    def passes(self, threshold: int = 5) -> bool:
        return self.s_total >= threshold


class AugmentationQualityFilter:
    """Three-perspective quality control filter (S_total = S_sem + S_ling + S_rel >= 5)."""

    DEFAULT_THRESHOLD: int = 5

    @classmethod
    def evaluate_scores(cls, s_sem: int, s_ling: int, s_rel: int, threshold: int = DEFAULT_THRESHOLD) -> Tuple[int, bool]:
        for name, val in (("S_sem", s_sem), ("S_ling", s_ling), ("S_rel", s_rel)):
            if val not in (0, 1, 2):
                raise ValueError(f"{name} must be in {{0, 1, 2}}, got {val}")
        total = s_sem + s_ling + s_rel
        return total, total >= threshold

    @classmethod
    def export_review_sheet(cls, augmented_rows: Iterable[Dict[str, str]], output_csv: Path) -> int:
        """Export augmented candidates into a manual-review CSV rubric sheet."""
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "source_id",
            "augmentation_method",
            "original_text",
            "augmented_text",
            "S_sem",
            "S_ling",
            "S_rel",
            "notes",
        ]
        count = 0
        with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in augmented_rows:
                if str(row.get("is_augmented", "")).lower() != "true":
                    continue
                writer.writerow({
                    "source_id": row.get("source_id", ""),
                    "augmentation_method": row.get("augmentation_method", ""),
                    "original_text": row.get("original_text", ""),
                    "augmented_text": row.get("Low_Requirements", row.get("augmented_text", "")),
                    "S_sem": "",
                    "S_ling": "",
                    "S_rel": "",
                    "notes": "",
                })
                count += 1
        return count

    @classmethod
    def filter_reviewed_rows(
        cls,
        reviewed_rows: Sequence[Dict[str, object]],
        threshold: int = DEFAULT_THRESHOLD,
    ) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
        """Partition manually scored augmented rows into retained (S_total >= 5) and discarded."""
        retained: List[Dict[str, object]] = []
        discarded: List[Dict[str, object]] = []
        for row in reviewed_rows:
            s_sem = int(row["S_sem"])
            s_ling = int(row["S_ling"])
            s_rel = int(row["S_rel"])
            total, passed = cls.evaluate_scores(s_sem, s_ling, s_rel, threshold=threshold)
            enriched = dict(row)
            enriched["S_total"] = total
            if passed:
                retained.append(enriched)
            else:
                discarded.append(enriched)
        return retained, discarded


def preprocess_requirement_text(
    text: str,
    *,
    top_k_sentences: int = 3,
    extractor: Optional[TextRankExtractor] = None,
    parser: Optional[DependencyParser] = None,
) -> Dict[str, object]:
    """Run Section 3.1.2 text preprocessing: TextRank extraction -> dependency parsing."""
    ext = extractor or TextRankExtractor()
    dep = parser or DependencyParser()
    condensed = ext.extract(text, top_k=top_k_sentences)
    parsed = dep.parse(condensed)
    return {
        "original_text": text,
        "condensed_text": condensed,
        "dependency_analysis": parsed,
    }
