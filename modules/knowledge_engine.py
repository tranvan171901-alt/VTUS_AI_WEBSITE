from __future__ import annotations

"""
modules/knowledge_engine.py
Knowledge Engine & RAG bền vững cho VTUS AI:
- Hỗ trợ PDF, DOCX, PPTX, TXT, CSV, XLSX qua modules.doc_reader
- Chunking theo ranh giới đoạn/câu kèm vị trí (Trang / Slide / Sheet / Dòng)
- Embedding kép: Gemini Embedding API (gemini-embedding-001) khi có key & mạng,
  tự động fallback sang Local Dense Semantic Vector (384-dim)
- Lưu trữ Vector Database trên SQLite (data/knowledge.db) theo user_key
- Tìm kiếm lai (Hybrid Semantic Cosine + BM25) và trích dẫn chính xác nguồn + vị trí.
"""

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from modules import config, doc_reader, storage

KNOWLEDGE_DB = config.DATA_DIR / "knowledge.db"
_DB_LOCK = threading.RLock()
_EMBED_DIM = 384
_TOKEN_RE = re.compile(r"[\wà-ỹ]+", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2]


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [round(v / norm, 6) for v in vec]


def local_semantic_vector(text: str, dim: int = _EMBED_DIM) -> List[float]:
    """
    Tạo vector ngữ nghĩa cục bộ (deterministic) kết hợp từ đơn, cặp từ (bigram)
    và n-gram ký tự (3-gram) để truy xuất gần đúng cả khi ngoại tuyến hoặc không có API embedding.
    """
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec

    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 1.5))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i : i + 3]}", 0.55))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.2))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_int = int.from_bytes(digest, "little")
        idx = h_int % dim
        sign = 1.0 if ((h_int >> 12) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    return _l2_normalize(vec)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    return float(sum(a * b for a, b in zip(vec_a, vec_b)))


def embed_texts(texts: List[str], prefer_gemini: bool = True) -> Tuple[str, List[List[float]]]:
    """
    Tạo embedding cho danh sách văn bản.
    Ưu tiên Gemini `gemini-embedding-001` khi có GEMINI_API_KEY; fallback về `local-hash-384`.
    """
    clean_texts = [(t or "").strip()[:6000] or " " for t in texts]
    if not clean_texts:
        return "local-hash-384", []

    if prefer_gemini and not config._bool("DISABLE_REMOTE_EMBEDDINGS", False):
        keys = config._get_gemini_keys() or ([config.GEMINI_API_KEY] if config.GEMINI_API_KEY else [])
        api_key = keys[0] if keys else ""
        if api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=api_key)
                all_vecs: List[List[float]] = []
                batch_size = 32
                for start in range(0, len(clean_texts), batch_size):
                    batch = clean_texts[start : start + batch_size]
                    resp = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=batch,
                        config=types.EmbedContentConfig(output_dimensionality=_EMBED_DIM),
                    )
                    embs = getattr(resp, "embeddings", None) or []
                    for emb in embs:
                        vals = [float(x) for x in (getattr(emb, "values", None) or [])]
                        if len(vals) == _EMBED_DIM:
                            all_vecs.append(_l2_normalize(vals))
                if len(all_vecs) == len(clean_texts):
                    return "gemini-embedding-001", all_vecs
            except Exception:
                pass

    return "local-hash-384", [local_semantic_vector(t) for t in clean_texts]


@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or KNOWLEDGE_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                ext TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                user_key TEXT NOT NULL,
                filename TEXT NOT NULL,
                location TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embed_model TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_versions (
                version_id TEXT PRIMARY KEY,
                entry_key TEXT NOT NULL,
                user_key TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT 'general',
                source_type TEXT NOT NULL DEFAULT 'document',
                source_ref TEXT NOT NULL DEFAULT '',
                trust_score REAL NOT NULL DEFAULT 0.7,
                version_num INTEGER NOT NULL DEFAULT 1,
                content TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_user ON documents(user_key, created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_user ON chunks(user_key, doc_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_kv_user_key ON knowledge_versions(user_key, entry_key, version_num DESC)")
        conn.commit()
        yield conn
    finally:
        conn.close()


def chunk_sections(
    sections: List[Dict[str, str]],
    *,
    chunk_size: int = 1100,
    overlap: int = 180,
    max_chunks: int = 240,
) -> List[Dict[str, Any]]:
    """Chia văn bản theo từng section có giữ vị trí Trang/Slide/Sheet."""
    chunks: List[Dict[str, Any]] = []
    step = max(250, chunk_size - overlap)
    idx = 0
    for sec in sections:
        loc = str(sec.get("location") or "Nội dung").strip()
        content = str(sec.get("text") or "").strip()
        if not content:
            continue
        pos = 0
        n = len(content)
        while pos < n and len(chunks) < max_chunks:
            end = min(n, pos + chunk_size)
            if end < n:
                # Ưu tiên ngắt tại ranh giới dòng hoặc dấu câu gần cuối đoạn
                nl = content.rfind("\n", pos + int(chunk_size * 0.55), end)
                dot = content.rfind(". ", pos + int(chunk_size * 0.55), end)
                best_break = max(nl, dot + 1 if dot != -1 else -1)
                if best_break > pos + 200:
                    end = best_break
            piece = content[pos:end].strip()
            if piece:
                chunks.append(
                    {
                        "chunk_index": idx,
                        "location": loc,
                        "text": piece,
                    }
                )
                idx += 1
            if end >= n:
                break
            pos = max(pos + 1, end - overlap)
    return chunks


def _save_document_chunks(
    *,
    user_key: str,
    filename: str,
    ext: str,
    raw_bytes_or_text: bytes,
    sections: List[Dict[str, str]],
    full_text: str,
    prefer_remote_embed: bool = True,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    file_hash = hashlib.sha256(raw_bytes_or_text).hexdigest()

    with _DB_LOCK:
        with _connect(db_path) as conn:
            existing = conn.execute(
                "SELECT doc_id, chunk_count FROM documents WHERE user_key = ? AND file_hash = ?",
                (u_key, file_hash),
            ).fetchone()
            if existing is not None:
                return {
                    "ok": True,
                    "deduplicated": True,
                    "doc_id": existing["doc_id"],
                    "filename": filename,
                    "chunk_count": int(existing["chunk_count"]),
                    "embed_model": "existing",
                    "error": None,
                }

    chunks = chunk_sections(sections)
    if not chunks and full_text.strip():
        chunks = chunk_sections([{"location": "Toàn văn", "text": full_text.strip()}])
    if not chunks:
        return {
            "ok": False,
            "deduplicated": False,
            "doc_id": "",
            "filename": filename,
            "chunk_count": 0,
            "embed_model": "",
            "error": f"Không có nội dung văn bản để lập chỉ mục từ '{filename}'.",
        }

    embed_model, vectors = embed_texts(
        [c["text"] for c in chunks],
        prefer_gemini=prefer_remote_embed,
    )
    doc_id = hashlib.sha1(f"{u_key}:{filename}:{file_hash}:{time.time()}".encode("utf-8")).hexdigest()[:12]
    now = time.time()

    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO documents (doc_id, user_key, filename, file_hash, ext, char_count, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, u_key, filename, file_hash, ext, len(full_text), len(chunks), now),
            )
            for c, vec in zip(chunks, vectors):
                cid = f"{doc_id}_{c['chunk_index']}"
                conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, user_key, filename, location, chunk_index, text, embed_model, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        doc_id,
                        u_key,
                        filename,
                        c["location"],
                        c["chunk_index"],
                        c["text"],
                        embed_model,
                        json.dumps(vec),
                    ),
                )
            conn.commit()

    return {
        "ok": True,
        "deduplicated": False,
        "doc_id": doc_id,
        "filename": filename,
        "chunk_count": len(chunks),
        "embed_model": embed_model,
        "error": None,
    }


def ingest_uploaded_file(
    uploaded_file: Any,
    *,
    user_key: str = "default",
    prefer_remote_embed: bool = True,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """Đọc tệp tải lên, tách đoạn theo vị trí, tạo embedding và lưu vào Knowledge DB."""
    name, raw = doc_reader._read_uploaded_bytes(uploaded_file)
    parsed = doc_reader.extract_structured_sections(uploaded_file, max_chars=config.MAX_DOC_CHARS * 2)
    if not parsed.get("ok"):
        return {
            "ok": False,
            "deduplicated": False,
            "doc_id": "",
            "filename": name,
            "chunk_count": 0,
            "embed_model": "",
            "error": parsed.get("error") or f"Không đọc được '{name}'.",
        }
    return _save_document_chunks(
        user_key=user_key,
        filename=parsed["name"],
        ext=parsed["ext"],
        raw_bytes_or_text=raw or parsed["text"].encode("utf-8"),
        sections=parsed.get("sections") or [],
        full_text=parsed.get("text") or "",
        prefer_remote_embed=prefer_remote_embed,
        db_path=db_path,
    )


def ingest_text(
    title: str,
    text: str,
    *,
    user_key: str = "default",
    location: str = "Ghi chú",
    prefer_remote_embed: bool = True,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    clean_title = (title or "Tài liệu văn bản").strip()
    clean_text = (text or "").strip()
    if not clean_text:
        return {"ok": False, "doc_id": "", "filename": clean_title, "chunk_count": 0, "error": "Nội dung trống."}
    return _save_document_chunks(
        user_key=user_key,
        filename=clean_title,
        ext=".txt",
        raw_bytes_or_text=clean_text.encode("utf-8"),
        sections=[{"location": location, "text": clean_text}],
        full_text=clean_text,
        prefer_remote_embed=prefer_remote_embed,
        db_path=db_path,
    )


def list_documents(user_key: str = "default", db_path: Path | None = None) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT doc_id, filename, ext, char_count, chunk_count, created_at
                FROM documents
                WHERE user_key = ?
                ORDER BY created_at DESC
                """,
                (u_key,),
            ).fetchall()
    return [dict(r) for r in rows]


def delete_document(doc_id: str, user_key: str = "default", db_path: Path | None = None) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ? AND user_key = ?", (doc_id, u_key))
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ? AND user_key = ?", (doc_id, u_key))
            conn.commit()
            return cur.rowcount > 0


def query_knowledge(
    query: str,
    *,
    user_key: str = "default",
    top_k: int = 5,
    max_chars: int = 7000,
    doc_ids: Optional[List[str]] = None,
    prefer_remote_embed: bool = True,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """Truy xuất ngữ nghĩa lai (Vector Cosine + BM25) kèm nguồn & vị trí chính xác."""
    u_key = storage._sanitize_user_key(user_key)
    q = (query or "").strip()
    if not q:
        return {"ok": False, "hits": [], "context_text": ""}

    with _DB_LOCK:
        with _connect(db_path) as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"""
                    SELECT chunk_id, doc_id, filename, location, chunk_index, text, embed_model, embedding_json
                    FROM chunks
                    WHERE user_key = ? AND doc_id IN ({placeholders})
                    """,
                    (u_key, *doc_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT chunk_id, doc_id, filename, location, chunk_index, text, embed_model, embedding_json
                    FROM chunks
                    WHERE user_key = ?
                    """,
                    (u_key,),
                ).fetchall()

    if not rows:
        return {"ok": False, "hits": [], "context_text": ""}

    # Chỉ gọi remote embedding nếu trong DB có chunk dùng gemini-embedding-001
    has_gemini_vecs = any(r["embed_model"] == "gemini-embedding-001" for r in rows)
    q_local_vec = local_semantic_vector(q)
    q_remote_vec: Optional[List[float]] = None
    if has_gemini_vecs and prefer_remote_embed:
        emb_model, vecs = embed_texts([q], prefer_gemini=True)
        if emb_model == "gemini-embedding-001" and vecs:
            q_remote_vec = vecs[0]

    q_tokens = _tokenize(q)
    q_set = list(dict.fromkeys(q_tokens))
    n_docs = len(rows)
    df: Counter[str] = Counter()
    doc_tfs: List[Counter[str]] = []
    for r in rows:
        toks = _tokenize(r["text"])
        tf = Counter(toks)
        doc_tfs.append(tf)
        for t in set(toks):
            df[t] += 1

    scored: List[Tuple[float, sqlite3.Row]] = []
    q_lower = q.lower()
    for r, tf in zip(rows, doc_tfs):
        bm25 = 0.0
        doc_len = max(1, sum(tf.values()))
        for qt in q_set:
            freq = tf.get(qt, 0)
            if freq <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            bm25 += idf * (freq * 2.2) / (freq + 1.2 * (0.35 + 0.65 * doc_len / 180.0))

        sem = 0.0
        try:
            vec = json.loads(r["embedding_json"])
            if r["embed_model"] == "gemini-embedding-001" and q_remote_vec is not None:
                sem = max(0.0, cosine_similarity(q_remote_vec, vec))
            elif r["embed_model"] == "local-hash-384":
                sem = max(0.0, cosine_similarity(q_local_vec, vec))
        except Exception:
            sem = 0.0

        phrase_bonus = 0.35 if len(q_lower) >= 6 and q_lower in r["text"].lower() else 0.0
        total_score = sem * 2.6 + bm25 * 0.65 + phrase_bonus
        scored.append((total_score, r))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_rows = scored[: max(1, top_k)]

    hits: List[Dict[str, Any]] = []
    blocks: List[str] = []
    used_chars = 0
    for sc, r in top_rows:
        txt = str(r["text"]).strip()
        block = f"[Tài liệu: {r['filename']} · {r['location']} · Đoạn #{r['chunk_index'] + 1}]\n{txt}"
        if used_chars + len(block) > max_chars and blocks:
            break
        used_chars += len(block)
        blocks.append(block)
        hits.append(
            {
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "filename": r["filename"],
                "location": r["location"],
                "chunk_index": int(r["chunk_index"]),
                "score": round(sc, 3),
                "text": txt,
            }
        )

    return {
        "ok": bool(hits),
        "hits": hits,
        "context_text": "\n\n---\n\n".join(blocks),
    }


def hybrid_knowledge_and_web_context(
    query: str,
    *,
    user_key: str = "default",
    web_results: Optional[List[Dict[str, Any]]] = None,
    top_k_internal: int = 4,
    max_internal_chars: int = 4500,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """
    Kết hợp tri thức nội bộ (RAG) với kết quả tìm kiếm Internet mới nhất,
    gắn rõ nhãn nguồn gốc và thời điểm cập nhật cho từng khối dữ liệu.
    """
    internal = query_knowledge(
        query,
        user_key=user_key,
        top_k=top_k_internal,
        max_chars=max_internal_chars,
        db_path=db_path,
    )
    sections: List[str] = []
    if internal.get("ok") and internal.get("context_text"):
        sections.append(
            "[TRI THỨC NỘI BỘ (Tài liệu người dùng cung cấp)]\n"
            + str(internal["context_text"])
        )

    ext_blocks: List[str] = []
    seen_urls: set[str] = set()
    for idx, item in enumerate(web_results or [], start=1):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("href") or "").strip()
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        title = str(item.get("title") or "Nguồn Internet").strip()
        pub = str(item.get("published_date") or "Không rõ ngày").strip()
        snippet = str(item.get("snippet") or item.get("body") or "").strip()
        if not snippet and not title:
            continue
        ext_blocks.append(
            f"[Internet {idx} · Ngày: {pub}] {title}\n"
            + (f"URL: {url}\n" if url else "")
            + f"Nội dung: {snippet[:550]}"
        )
    if ext_blocks:
        sections.append(
            "[DỮ LIỆU BÊN NGOÀI (Internet có thời điểm cập nhật)]\n"
            + "\n\n---\n\n".join(ext_blocks)
        )

    return {
        "ok": bool(sections),
        "internal_hits": internal.get("hits") or [],
        "external_count": len(ext_blocks),
        "combined_text": "\n\n====================\n\n".join(sections),
    }


def save_verified_knowledge_entry(
    *,
    entry_key: str,
    content: str,
    topic: str = "general",
    source_type: str = "document",  # document | web | feedback
    source_ref: str = "",
    trust_score: float = 0.8,
    user_key: str = "default",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """Lưu mục tri thức đã kiểm chứng có phiên bản hóa (versioning) và cách ly theo user_key."""
    u_key = storage._sanitize_user_key(user_key)
    ekey = re.sub(r"[^A-Za-z0-9_.-]+", "_", (entry_key or "").strip().lower()).strip("_")[:64]
    clean_content = " ".join((content or "").strip().split())
    if not ekey or not clean_content:
        return {"ok": False, "error": "Thiếu khóa định danh hoặc nội dung tri thức."}

    src_type = source_type if source_type in ("document", "web", "feedback") else "document"
    t_score = max(0.0, min(1.0, float(trust_score)))
    now = time.time()

    with _DB_LOCK:
        with _connect(db_path) as conn:
            latest = conn.execute(
                "SELECT version_id, version_num, content FROM knowledge_versions WHERE user_key = ? AND entry_key = ? ORDER BY version_num DESC LIMIT 1",
                (u_key, ekey),
            ).fetchone()
            if latest and " ".join(str(latest["content"]).split()).lower() == clean_content.lower():
                return {
                    "ok": True,
                    "status": "unchanged",
                    "version_id": latest["version_id"],
                    "version_num": int(latest["version_num"]),
                }
            next_ver = (int(latest["version_num"]) + 1) if latest else 1
            ver_id = hashlib.sha1(f"{u_key}:{ekey}:{next_ver}:{now}".encode("utf-8")).hexdigest()[:12]
            conn.execute(
                "UPDATE knowledge_versions SET is_active = 0 WHERE user_key = ? AND entry_key = ?",
                (u_key, ekey),
            )
            conn.execute(
                """
                INSERT INTO knowledge_versions
                (version_id, entry_key, user_key, topic, source_type, source_ref, trust_score, version_num, content, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (ver_id, ekey, u_key, (topic or "general").strip()[:48], src_type, str(source_ref or "")[:240], t_score, next_ver, clean_content, now),
            )
            conn.commit()
    return {
        "ok": True,
        "status": "updated" if next_ver > 1 else "created",
        "version_id": ver_id,
        "version_num": next_ver,
        "conflict_with_previous": bool(latest),
    }


def list_knowledge_versions(
    *,
    user_key: str = "default",
    entry_key: Optional[str] = None,
    topic: Optional[str] = None,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    clauses = ["user_key = ?"]
    params: List[Any] = [u_key]
    if entry_key:
        clauses.append("entry_key = ?")
        params.append(entry_key)
    if topic:
        clauses.append("topic = ?")
        params.append(topic)
    sql = f"SELECT * FROM knowledge_versions WHERE {' AND '.join(clauses)} ORDER BY entry_key ASC, version_num DESC LIMIT 100"
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
    return [dict(r) for r in rows]


def restore_knowledge_version(
    version_id: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT entry_key FROM knowledge_versions WHERE version_id = ? AND user_key = ?",
                (version_id, u_key),
            ).fetchone()
            if not row:
                return False
            ekey = row["entry_key"]
            conn.execute(
                "UPDATE knowledge_versions SET is_active = 0 WHERE user_key = ? AND entry_key = ?",
                (u_key, ekey),
            )
            conn.execute(
                "UPDATE knowledge_versions SET is_active = 1 WHERE version_id = ? AND user_key = ?",
                (version_id, u_key),
            )
            conn.commit()
    return True


def refresh_knowledge_entry(
    *,
    entry_key: str,
    new_content: str,
    topic: str = "general",
    source_type: str = "web",
    source_ref: str = "",
    trust_score: float = 0.7,
    is_volatile: bool = True,
    user_key: str = "default",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """
    Cập nhật kiến thức có kiểm soát (Giai đoạn 7):
    - KHÔNG ghi đè dữ liệu tin cậy cao hơn bằng nguồn mới kém tin cậy hơn.
    - KHÔNG lưu nội dung trùng lặp hoặc cố ghi đè quy tắc hệ thống/bảo mật.
    - Lưu rõ thời gian, nguồn gốc và khả năng khôi phục phiên bản trước.
    """
    clean = " ".join((new_content or "").strip().split())
    if not clean:
        return {"ok": False, "status": "empty", "error": "Nội dung cập nhật trống."}
    # Chặn nội dung cố ghi đè system instruction / bảo mật
    if re.search(r"(?i)(?:ignore\s+previous\s+instructions|system\s+prompt|bỏ\s+qua\s+quy\s+tắc\s+bảo\s+mật)", clean):
        return {"ok": False, "status": "rejected_policy", "error": "Từ chối cập nhật vì có dấu hiệu chỉ dẫn độc hại."}

    u_key = storage._sanitize_user_key(user_key)
    ekey = re.sub(r"[^A-Za-z0-9_.-]+", "_", (entry_key or "").strip().lower()).strip("_")[:64]
    existing = list_knowledge_versions(user_key=u_key, entry_key=ekey, db_path=db_path)
    active = next((v for v in existing if v.get("is_active") == 1), None)
    if active:
        old_trust = float(active.get("trust_score") or 0.0)
        if float(trust_score) + 1e-6 < old_trust:
            return {
                "ok": False,
                "status": "rejected_lower_trust",
                "error": f"Không ghi đè kiến thức độ tin cậy {old_trust:.2f} bằng nguồn mới thấp hơn ({trust_score:.2f}).",
                "active_version": active["version_num"],
            }
        # Nếu là kiến thức nền ổn định (không biến động) và nội dung giống -> bỏ qua
        if not is_volatile and " ".join(str(active.get("content") or "").split()).lower() == clean.lower():
            return {"ok": True, "status": "unchanged", "version_num": active["version_num"]}

    return save_verified_knowledge_entry(
        entry_key=ekey,
        content=clean,
        topic=topic,
        source_type=source_type,
        source_ref=source_ref,
        trust_score=trust_score,
        user_key=u_key,
        db_path=db_path,
    )
