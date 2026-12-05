import hashlib

import pytest

from rag_study.loader import PageText
from rag_study.manifest import (
    FileRecord,
    Manifest,
    ReindexRequiredError,
    compute_diff,
    compute_signature,
)


def _manifest(tmp_path):
    return Manifest(tmp_path / "storage")


def _record(rel_path: str, sha256: str = "deadbeef", status: str = "indexed") -> FileRecord:
    return FileRecord(
        rel_path=rel_path,
        sha256=sha256,
        size=10,
        indexed_at="2026-01-01T00:00:00+00:00",
        chunk_count=1,
        status=status,
        error=None,
        via_ocr=False,
        file_type="txt",
        folder="",
    )


def test_diff_classifies_new_changed_removed_unchanged(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    manifest = _manifest(tmp_path)

    (docs_dir / "unchanged.txt").write_bytes(b"same content")
    (docs_dir / "changed.txt").write_bytes(b"new content")
    (docs_dir / "new.txt").write_bytes(b"brand new")

    unchanged_hash = hashlib.sha256(b"same content").hexdigest()
    old_changed_hash = hashlib.sha256(b"old content").hexdigest()

    manifest.upsert_file(_record("unchanged.txt", sha256=unchanged_hash))
    manifest.upsert_file(_record("changed.txt", sha256=old_changed_hash))
    manifest.upsert_file(_record("removed.txt", sha256="whatever"))

    diff = compute_diff(docs_dir, manifest)

    assert diff.new == ["new.txt"]
    assert diff.changed == ["changed.txt"]
    assert diff.removed == ["removed.txt"]
    assert diff.unchanged == ["unchanged.txt"]
    assert diff.hashes["new.txt"] == hashlib.sha256(b"brand new").hexdigest()
    assert diff.hashes["unchanged.txt"] == unchanged_hash


def test_diff_retries_files_with_error_status_as_changed(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    manifest = _manifest(tmp_path)

    (docs_dir / "falhou.pdf").write_bytes(b"conteudo")
    same_hash = hashlib.sha256(b"conteudo").hexdigest()
    manifest.upsert_file(_record("falhou.pdf", sha256=same_hash, status="error"))

    diff = compute_diff(docs_dir, manifest)

    assert diff.changed == ["falhou.pdf"]
    assert diff.unchanged == []


def test_diff_only_limits_new_and_removed_to_subfolder(tmp_path):
    docs_dir = tmp_path / "docs"
    (docs_dir / "a").mkdir(parents=True)
    (docs_dir / "b").mkdir()
    manifest = _manifest(tmp_path)

    (docs_dir / "a" / "novo_a.txt").write_bytes(b"a")
    (docs_dir / "b" / "novo_b.txt").write_bytes(b"b")
    manifest.upsert_file(_record("a/sumiu_a.txt", sha256="x"))
    manifest.upsert_file(_record("b/sumiu_b.txt", sha256="x"))

    diff = compute_diff(docs_dir, manifest, only=docs_dir / "a")

    assert diff.new == ["a/novo_a.txt"]
    assert diff.removed == ["a/sumiu_a.txt"]


def test_signature_changes_with_model_chunk_size_and_docs_dir():
    base = compute_signature("model-a", 256, "/docs")

    assert compute_signature("model-b", 256, "/docs") != base
    assert compute_signature("model-a", 512, "/docs") != base
    assert compute_signature("model-a", 256, "/outro") != base
    assert compute_signature("model-a", 256, "/docs") == base


def test_require_signature_raises_on_mismatch_and_accepts_unset(tmp_path):
    manifest = _manifest(tmp_path)

    manifest.require_signature("sig-1")  # ainda não havia assinatura: aceita e grava
    manifest.require_signature("sig-1")  # mesma assinatura: ok

    with pytest.raises(ReindexRequiredError):
        manifest.require_signature("sig-2")


def test_replace_pages_roundtrip_and_delete_file_cascades(tmp_path):
    manifest = _manifest(tmp_path)
    manifest.upsert_file(_record("doc.txt"))
    pages = [PageText(1, "pagina um", False), PageText(2, "pagina dois", True)]

    manifest.replace_pages("doc.txt", pages)
    assert manifest.get_pages("doc.txt") == pages

    manifest.delete_file("doc.txt")

    assert manifest.get_pages("doc.txt") == []
    assert manifest.get_file("doc.txt") is None


def test_reset_keeps_records_but_clears_files(tmp_path):
    manifest = _manifest(tmp_path)
    manifest.upsert_file(_record("doc.txt"))
    manifest.replace_pages("doc.txt", [PageText(1, "texto", False)])
    manifest.conn.execute(
        "INSERT INTO records (rel_path, profile, category, field, value, origin, updated_at) "
        "VALUES ('doc.txt', 'ir', 'rendimentos', 'valor', '100', 'claude', '2026-01-01')"
    )
    manifest.conn.commit()

    manifest.reset()

    assert manifest.list_files() == []
    assert manifest.get_pages("doc.txt") == []
    records = manifest.conn.execute("SELECT * FROM records").fetchall()
    assert len(records) == 1
