import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from rag_study.loader import PageText
from rag_study.paths import iter_files, to_rel_path

_HASH_BLOCK_SIZE = 1024 * 1024  # 1 MiB
_DB_FILE_NAME = "manifest.sqlite3"


class ReindexRequiredError(Exception):
    """Raised when the stored index signature no longer matches the current one."""


@dataclass
class FileRecord:
    rel_path: str
    sha256: str
    size: int
    indexed_at: str
    chunk_count: int
    status: str  # "indexed" | "error" | "empty"
    error: str | None
    via_ocr: bool
    file_type: str
    folder: str


@dataclass
class Diff:
    new: list[str]
    changed: list[str]
    removed: list[str]
    unchanged: list[str]
    hashes: dict[str, str]


def compute_signature(model_name: str, chunk_size: int, docs_dir: Path | str | None) -> str:
    """A fingerprint of everything that invalidates existing chunks/embeddings."""
    raw = f"{model_name}|{chunk_size}|{docs_dir}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_HASH_BLOCK_SIZE):
            hasher.update(block)
    return hasher.hexdigest()


def _row_to_record(row: sqlite3.Row) -> FileRecord:
    return FileRecord(
        rel_path=row["rel_path"],
        sha256=row["sha256"],
        size=row["size"],
        indexed_at=row["indexed_at"],
        chunk_count=row["chunk_count"],
        status=row["status"],
        error=row["error"],
        via_ocr=bool(row["via_ocr"]),
        file_type=row["file_type"],
        folder=row["folder"],
    )


class Manifest:
    def __init__(self, storage_dir: Path):
        self.storage_dir = storage_dir
        storage_dir.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(storage_dir / _DB_FILE_NAME)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    @staticmethod
    def exists(storage_dir: Path) -> bool:
        return (storage_dir / _DB_FILE_NAME).exists()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS files (
                rel_path TEXT PRIMARY KEY,
                sha256 TEXT,
                size INTEGER,
                indexed_at TEXT,
                chunk_count INTEGER,
                status TEXT,
                error TEXT,
                via_ocr INTEGER,
                file_type TEXT,
                folder TEXT
            );
            CREATE TABLE IF NOT EXISTS pages (
                rel_path TEXT,
                page INTEGER,
                text TEXT,
                via_ocr INTEGER
            );
            CREATE TABLE IF NOT EXISTS records (
                rel_path TEXT,
                profile TEXT,
                category TEXT,
                field TEXT,
                value TEXT,
                origin TEXT,
                updated_at TEXT
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id, rel_path, page UNINDEXED, text,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- meta -----------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self.conn.commit()

    def require_signature(self, expected: str) -> None:
        current = self.get_meta("signature")
        if current is None:
            self.set_meta("signature", expected)
            return
        if current != expected:
            raise ReindexRequiredError(
                "Index signature changed (model/chunk_size/docs_dir); run with --full."
            )

    # -- files ------------------------------------------------------------
    def get_file(self, rel_path: str) -> FileRecord | None:
        row = self.conn.execute(
            "SELECT * FROM files WHERE rel_path = ?", (rel_path,)
        ).fetchone()
        return _row_to_record(row) if row else None

    def list_files(self) -> list[FileRecord]:
        rows = self.conn.execute("SELECT * FROM files ORDER BY rel_path").fetchall()
        return [_row_to_record(row) for row in rows]

    def upsert_file(self, record: FileRecord) -> None:
        self.conn.execute(
            """
            INSERT INTO files (rel_path, sha256, size, indexed_at, chunk_count,
                                status, error, via_ocr, file_type, folder)
            VALUES (:rel_path, :sha256, :size, :indexed_at, :chunk_count,
                    :status, :error, :via_ocr, :file_type, :folder)
            ON CONFLICT(rel_path) DO UPDATE SET
                sha256 = excluded.sha256,
                size = excluded.size,
                indexed_at = excluded.indexed_at,
                chunk_count = excluded.chunk_count,
                status = excluded.status,
                error = excluded.error,
                via_ocr = excluded.via_ocr,
                file_type = excluded.file_type,
                folder = excluded.folder
            """,
            {
                "rel_path": record.rel_path,
                "sha256": record.sha256,
                "size": record.size,
                "indexed_at": record.indexed_at,
                "chunk_count": record.chunk_count,
                "status": record.status,
                "error": record.error,
                "via_ocr": int(record.via_ocr),
                "file_type": record.file_type,
                "folder": record.folder,
            },
        )
        self.conn.commit()

    # -- pages ------------------------------------------------------------
    def replace_pages(self, rel_path: str, pages: list[PageText]) -> None:
        self.conn.execute("DELETE FROM pages WHERE rel_path = ?", (rel_path,))
        self.conn.executemany(
            "INSERT INTO pages (rel_path, page, text, via_ocr) VALUES (?, ?, ?, ?)",
            [(rel_path, page.page, page.text, int(page.via_ocr)) for page in pages],
        )
        self.conn.commit()

    def get_pages(self, rel_path: str) -> list[PageText]:
        rows = self.conn.execute(
            "SELECT page, text, via_ocr FROM pages WHERE rel_path = ? ORDER BY page",
            (rel_path,),
        ).fetchall()
        return [PageText(row["page"], row["text"], bool(row["via_ocr"])) for row in rows]

    # -- deletion / reset ---------------------------------------------------
    def clear_content(self, rel_path: str) -> None:
        self.conn.execute("DELETE FROM pages WHERE rel_path = ?", (rel_path,))
        self.conn.execute("DELETE FROM chunks_fts WHERE rel_path = ?", (rel_path,))
        self.conn.commit()

    def delete_file(self, rel_path: str) -> None:
        self.clear_content(rel_path)
        self.conn.execute("DELETE FROM files WHERE rel_path = ?", (rel_path,))
        self.conn.execute("DELETE FROM records WHERE rel_path = ?", (rel_path,))
        self.conn.commit()

    def reset(self) -> None:
        """Clear everything derived from the docs, but keep `records` (manual edits)."""
        self.conn.execute("DELETE FROM meta")
        self.conn.execute("DELETE FROM files")
        self.conn.execute("DELETE FROM pages")
        self.conn.execute("DELETE FROM chunks_fts")
        self.conn.commit()


def compute_diff(docs_dir: Path, manifest: Manifest, only: Path | None = None) -> Diff:
    new: list[str] = []
    changed: list[str] = []
    unchanged: list[str] = []
    hashes: dict[str, str] = {}

    current_rel_paths: set[str] = set()
    for file_path in iter_files(docs_dir, only=only):
        rel_path = to_rel_path(docs_dir, file_path)
        current_rel_paths.add(rel_path)
        sha256 = _hash_file(file_path)
        hashes[rel_path] = sha256

        existing = manifest.get_file(rel_path)
        if existing is None:
            new.append(rel_path)
        elif existing.status == "error" or existing.sha256 != sha256:
            changed.append(rel_path)
        else:
            unchanged.append(rel_path)

    scope_prefix = to_rel_path(docs_dir, only) if only is not None else None
    known_rel_paths = {
        record.rel_path
        for record in manifest.list_files()
        if scope_prefix is None or record.rel_path.startswith(scope_prefix)
    }
    removed = sorted(known_rel_paths - current_rel_paths)

    return Diff(
        new=sorted(new),
        changed=sorted(changed),
        removed=removed,
        unchanged=sorted(unchanged),
        hashes=hashes,
    )
