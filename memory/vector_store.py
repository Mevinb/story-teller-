"""
Vector Store — FAISS-based semantic memory.
Stores story text chunks as embeddings for semantic retrieval.
Uses sentence-transformers for lightweight CPU-based embedding.
"""
import os
import json
import logging
import hashlib
import re
import threading
from collections import OrderedDict
from typing import List, Optional
from dataclasses import dataclass, field

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

import config

logger = logging.getLogger(__name__)


@dataclass
class ChunkMetadata:
    """Metadata for a stored text chunk."""
    chapter: int
    scene: int
    characters: list = field(default_factory=list)
    location: str = ""
    memory_type: str = "plot"
    chunk_index: int = 0
    emotional_context: str = ""
    event_types: list = field(default_factory=list)
    timeline_position: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chapter": self.chapter,
            "scene": self.scene,
            "characters": self.characters,
            "location": self.location,
            "memory_type": self.memory_type,
            "chunk_index": self.chunk_index,
            "emotional_context": self.emotional_context,
            "event_types": self.event_types,
            "timeline_position": self.timeline_position,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkMetadata":
        return cls(**d)


@dataclass
class SearchResult:
    """A single search result from the vector store."""
    text: str
    score: float
    metadata: ChunkMetadata


class VectorStore:
    """
    FAISS-based vector memory for semantic search over story content.
    Uses all-MiniLM-L6-v2 for embeddings (~90MB, CPU-only).
    """

    def __init__(self, project_dir: str):
        self.project_dir = project_dir
        self.index_dir = os.path.join(project_dir, "vector_index")
        self.index_path = os.path.join(self.index_dir, "index.faiss")
        self.meta_path = os.path.join(self.index_dir, "metadata.json")
        self.texts_path = os.path.join(self.index_dir, "texts.json")
        self.manifest_path = os.path.join(self.index_dir, "manifest.json")

        os.makedirs(self.index_dir, exist_ok=True)

        self._model: Optional[SentenceTransformer] = None
        self._model_load_attempted = False
        self._using_fallback_embeddings = False
        self._index: Optional[faiss.Index] = None
        self._texts: List[str] = []
        self._metadata: List[dict] = []
        self._dimension: int = 384  # MiniLM-L6-v2 dimension
        # Guards all index/text mutations and persistence. RLock because
        # public methods may call each other while holding it.
        self._lock = threading.RLock()
        # LRU cache: OrderedDict preserves insertion order; recently-used
        # entries are moved to the end so the oldest (LRU) entry is always
        # at the front and is evicted first when the cache is full.
        self._embedding_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._embedding_cache_hits: int = 0
        self._embedding_cache_misses: int = 0
        self._cross_encoder: Optional[CrossEncoder] = None
        self._cross_encoder_load_attempted = False

    @property
    def cross_encoder(self) -> Optional[CrossEncoder]:
        """Lazy-load the cross-encoder model."""
        if self._cross_encoder is None and not self._cross_encoder_load_attempted:
            self._cross_encoder_load_attempted = True
            model_name = getattr(config, "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            if model_name:
                try:
                    logger.info("Loading cross-encoder model: %s", model_name)
                    self._cross_encoder = CrossEncoder(
                        model_name,
                        local_files_only=getattr(config, "EMBEDDING_LOCAL_FILES_ONLY", True),
                        device=getattr(config, "EMBEDDING_DEVICE", "cpu"),
                    )
                except Exception as exc:
                    logger.warning("Cross-encoder unavailable; using vector scores only: %s", exc)
        return self._cross_encoder

    @property
    def model(self) -> Optional[SentenceTransformer]:
        """Lazy-load the embedding model without making memory a single point of failure."""
        if self._model is None and not self._model_load_attempted:
            self._model_load_attempted = True
            try:
                logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL)
                self._model = SentenceTransformer(
                    config.EMBEDDING_MODEL,
                    local_files_only=getattr(config, "EMBEDDING_LOCAL_FILES_ONLY", True),
                    device=getattr(config, "EMBEDDING_DEVICE", "cpu"),
                )
                if hasattr(self._model, "get_embedding_dimension"):
                    self._dimension = self._model.get_embedding_dimension()
                else:
                    self._dimension = self._model.get_sentence_embedding_dimension()
                logger.info("Embedding dimension: %s", self._dimension)
            except Exception as exc:
                self._using_fallback_embeddings = True
                logger.warning(
                    "Embedding model unavailable; using deterministic lexical memory fallback: %s", exc
                )
        return self._model

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Return transformer embeddings, or deterministic offline lexical vectors."""
        model = self.model
        if model is not None:
            return model.encode(
                texts,
                convert_to_numpy=True,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).astype("float32")

        vectors = np.zeros((len(texts), self._dimension), dtype="float32")
        for row, text in enumerate(texts):
            # NOTE: r"[\w']+" — word characters + apostrophes. An escaped
            # backslash here ("[\\w']") silently matches only literal
            # backslash/w/apostrophe and destroys fallback retrieval quality.
            for token in re.findall(r"[\w']+", (text or "").lower()):
                value = int.from_bytes(
                    hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big"
                )
                vectors[row, value % self._dimension] += 1.0 if value & 1 else -1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors

    @property
    def index(self) -> faiss.Index:
        """Lazy-load or create the FAISS index."""
        with self._lock:
            if self._index is None:
                # Resolve the active embedding backend before choosing an
                # index dimension.  Otherwise custom-dimension models create
                # vectors that cannot be added to the default 384-d index.
                _ = self.model
                fingerprint = self._embedding_fingerprint()
                if os.path.exists(self.index_path):
                    self._index = faiss.read_index(self.index_path)
                    self._load_metadata()
                    old_fingerprint = None
                    if os.path.exists(self.manifest_path):
                        try:
                            with open(self.manifest_path, encoding="utf-8") as handle:
                                old_fingerprint = json.load(handle).get("embedding_fingerprint")
                        except (OSError, json.JSONDecodeError):
                            pass
                    if self._index.d != self._dimension or old_fingerprint != fingerprint:
                        logger.warning("Embedding backend changed; rebuilding semantic index.")
                        self._index = faiss.IndexFlatIP(self._dimension)
                        if self._texts:
                            self._index.add(self._encode(self._texts))
                        self._save()
                    else:
                        self._reconcile_mismatch_locked()
                    logger.info(
                        f"Loaded FAISS index: {self._index.ntotal} vectors"
                    )
                else:
                    self._index = faiss.IndexFlatIP(self._dimension)
                    logger.info("Created new FAISS index (Inner Product)")
            return self._index

    def _embedding_fingerprint(self) -> str:
        if self._using_fallback_embeddings or self._model is None:
            return f"lexical-blake2b-v1:{self._dimension}"
        return f"sentence-transformer:{config.EMBEDDING_MODEL}:{self._dimension}"

    def _reconcile_mismatch_locked(self) -> None:
        """Recover from a crash between index/metadata/texts writes.

        Keeps the longest consistent prefix of (vectors, texts, metadata)
        instead of wiping all semantic memory. Only falls back to an empty
        index when nothing can be salvaged.
        """
        if (
            self._index.ntotal == len(self._texts)
            and len(self._texts) == len(self._metadata)
        ):
            return

        consistent_n = min(self._index.ntotal, len(self._texts), len(self._metadata))
        logger.warning(
            "Vector index metadata mismatch "
            "(vectors=%s, texts=%s, metadata=%s); keeping %s consistent entries.",
            self._index.ntotal,
            len(self._texts),
            len(self._metadata),
            consistent_n,
        )

        recovered_index = faiss.IndexFlatIP(self._dimension)
        try:
            for i in range(consistent_n):
                recovered_index.add(self._index.reconstruct(i).reshape(1, -1))
        except Exception as exc:
            logger.error(
                "Vector reconstruction failed (%s); rebuilding embeddings from text.", exc
            )
            recovered_index = faiss.IndexFlatIP(self._dimension)
            if self._texts[:consistent_n]:
                recovered_index.add(self._encode(self._texts[:consistent_n]))

        self._texts = self._texts[:consistent_n]
        self._metadata = self._metadata[:consistent_n]
        self._embedding_cache.clear()
        self._index = recovered_index
        self._save()

    # ─── Chunking ─────────────────────────────────────────────────────

    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = None,
        overlap: int = None,
    ) -> List[str]:
        """
        Split text into overlapping chunks by approximate word count.
        Uses word-level splitting for more natural breaks.
        """
        chunk_size = chunk_size or config.CHUNK_SIZE
        overlap = overlap or config.CHUNK_OVERLAP

        words = text.split()
        if len(words) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            start += chunk_size - overlap

        return chunks

    # ─── Add / Index ──────────────────────────────────────────────────

    @staticmethod
    def _classify_chunk(text: str) -> str:
        """Classify a chunk as dialogue / action / description for typed recall.

        Cheap heuristic used when add_text is called with memory_type="auto":
        - dialogue: high density of quotation marks
        - action: multiple physical past-tense verbs
        - description: everything else
        """
        if not text:
            return "description"
        quote_chars = sum(text.count(c) for c in ('"', "\u201c", "\u201d"))
        # A usable voice sample needs a substantive exchange (≈3+ utterances)
        if quote_chars >= 6 or (quote_chars / max(len(text), 1) > 0.02
                                and quote_chars >= 2):
            return "dialogue"
        action_verbs = (
            "ran ", "walked ", "grabbed ", "threw ", "swung ", "jumped ",
            "slammed ", "dashed ", "lunged ", "punched ", "kicked ", "climbed ",
            "stormed ", "rushed ", "bolted ", "ducked ", "dodged ", "fled ",
            "leapt ", "spun ", "hurled ", "charged ", "crashed ",
        )
        lower = text.lower()
        hits = sum(1 for v in action_verbs if v in lower)
        if hits >= 2:
            return "action"
        return "description"

    def add_text(
        self,
        text: str,
        chapter: int,
        scene: int,
        characters: list = None,
        location: str = "",
        memory_type: str = "plot",
    ) -> int:
        """
        Chunk text and add all chunks to the FAISS index.
        Returns the number of chunks added.
        """
        chunks = self.chunk_text(text)
        if not chunks:
            return 0

        with self._lock:
            # Initialize/validate the persisted index before encoding so the
            # vectors and index always come from the same embedding backend.
            _ = self.index
            embeddings = self._encode(chunks)
            # Add to FAISS
            self.index.add(embeddings)

            # Store texts and metadata
            for i, chunk in enumerate(chunks):
                chunk_type = (
                    self._classify_chunk(chunk) if memory_type == "auto"
                    else memory_type
                )
                meta = ChunkMetadata(
                    chapter=chapter,
                    scene=scene,
                    characters=characters or [],
                    location=location,
                    memory_type=chunk_type,
                    chunk_index=len(self._texts),
                )
                self._texts.append(chunk)
                self._metadata.append(meta.to_dict())

            # Persist
            self._save()

            logger.debug(
                f"Added {len(chunks)} chunks from Ch{chapter}/Sc{scene} "
                f"(total: {self.index.ntotal})"
            )
        return len(chunks)

    # ─── Search ───────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = None,
        chapter_filter: int = None,
        memory_type: str = None,
    ) -> List[SearchResult]:
        """
        Semantic search over stored content.

        Args:
            query: Natural language search query
            top_k: Number of results to return
            chapter_filter: Optional - only return results from this chapter
            memory_type: Optional - only return chunks of this type
                (e.g. "dialogue", "action", "description")

        Returns:
            List of SearchResult sorted by relevance
        """
        top_k = top_k or config.TOP_K_RETRIEVAL

        with self._lock:
            if self.index.ntotal == 0:
                return []

            # Encode query — LRU cache keyed by query string
            if query in self._embedding_cache:
                # Cache hit: move to end (most-recently-used position)
                self._embedding_cache.move_to_end(query)
                query_embedding = self._embedding_cache[query]
                self._embedding_cache_hits += 1
            else:
                # Cache miss: encode and store
                query_embedding = self._encode([query])
                max_size = getattr(config, "EMBEDDING_CACHE_MAX_SIZE", 1024)
                if len(self._embedding_cache) >= max_size:
                    # Evict the least-recently-used entry (front of OrderedDict)
                    self._embedding_cache.popitem(last=False)
                self._embedding_cache[query] = query_embedding
                self._embedding_cache_misses += 1

            # Over-fetch when post-hoc filtering so we can still fill top_k
            _filtering = chapter_filter is not None or memory_type is not None
            search_k = top_k * 3 if _filtering else top_k
            search_k = min(search_k, self.index.ntotal)

            scores, indices = self.index.search(query_embedding, search_k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._texts):
                    continue

                meta = ChunkMetadata.from_dict(self._metadata[idx])

                if chapter_filter is not None and meta.chapter != chapter_filter:
                    continue
                if memory_type is not None and meta.memory_type != memory_type:
                    continue

                results.append(SearchResult(
                    text=self._texts[idx],
                    score=float(score),
                    metadata=meta,
                ))

                if len(results) >= top_k:
                    break

            return results

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return stats about the vector store."""
        with self._lock:
            return {
                "total_vectors": self.index.ntotal,
                "total_chunks": len(self._texts),
                "dimension": self._dimension,
                "index_file_exists": os.path.exists(self.index_path),
                "using_fallback_embeddings": self._using_fallback_embeddings,
            }

    def cache_info(self) -> dict:
        """Return embedding cache diagnostics."""
        total = self._embedding_cache_hits + self._embedding_cache_misses
        hit_rate = self._embedding_cache_hits / total if total > 0 else 0.0
        return {
            "cache_size": len(self._embedding_cache),
            "max_size": getattr(config, "EMBEDDING_CACHE_MAX_SIZE", 1024),
            "hits": self._embedding_cache_hits,
            "misses": self._embedding_cache_misses,
            "hit_rate": round(hit_rate, 3),
        }

    def prune_chapters(self, max_chapter: int) -> int:
        """
        Keep only vector chunks whose metadata chapter <= max_chapter.
        Returns number of chunks removed.
        """
        max_chapter = int(max_chapter)

        with self._lock:
            if self._index is None and not os.path.exists(self.index_path):
                return 0
            # Force-load any persisted index/metadata before pruning
            _ = self.index

            keep_indices = []
            for idx, meta_dict in enumerate(self._metadata):
                try:
                    meta = ChunkMetadata.from_dict(meta_dict)
                except Exception:
                    continue
                if int(meta.chapter) <= max_chapter:
                    keep_indices.append(idx)

            removed = len(self._metadata) - len(keep_indices)
            if removed <= 0:
                return 0

            kept_texts = [self._texts[i] for i in keep_indices]
            kept_metadata = [self._metadata[i] for i in keep_indices]

            self._texts = kept_texts
            self._metadata = kept_metadata
            self._embedding_cache.clear()

            # Rebuild FAISS index from remaining texts
            self._index = faiss.IndexFlatIP(self._dimension)
            if self._texts:
                embeddings = self._encode(self._texts)
                self._index.add(embeddings)

            self._save()
        logger.info("Pruned %s vector chunks for chapters > %s", removed, max_chapter)
        return removed

    # ─── Persistence ──────────────────────────────────────────────────

    def _save(self) -> None:
        """Persist FAISS index and metadata to disk (atomic per-file writes)."""
        faiss_tmp = self.index_path + ".tmp"
        meta_tmp = self.meta_path + ".tmp"
        texts_tmp = self.texts_path + ".tmp"
        manifest_tmp = self.manifest_path + ".tmp"

        faiss.write_index(self._index, faiss_tmp)
        with open(meta_tmp, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False)
        with open(texts_tmp, "w", encoding="utf-8") as f:
            json.dump(self._texts, f, ensure_ascii=False)
        with open(manifest_tmp, "w", encoding="utf-8") as f:
            json.dump({"embedding_fingerprint": self._embedding_fingerprint()}, f)

        # os.replace is atomic on POSIX and Windows; writing tmp files first
        # means a crash can never leave a truncated file in place.
        os.replace(faiss_tmp, self.index_path)
        os.replace(meta_tmp, self.meta_path)
        os.replace(texts_tmp, self.texts_path)
        os.replace(manifest_tmp, self.manifest_path)

    def _load_metadata(self) -> None:
        """Load texts and metadata from disk."""
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)
        if os.path.exists(self.texts_path):
            with open(self.texts_path, "r", encoding="utf-8") as f:
                self._texts = json.load(f)
