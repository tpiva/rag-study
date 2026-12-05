import pytest

from rag_study.paths import (
    PathOutsideError,
    iter_files,
    normalize_rel,
    resolve_within,
    to_rel_path,
)


def test_to_rel_path_is_posix_and_nfc(tmp_path):
    # Review Focus 2: nomes de arquivo acentuados precisam sobreviver intactos
    f = tmp_path / "saúde" / "recibo médico final.txt"
    f.parent.mkdir(parents=True)
    f.write_text("x", encoding="utf-8")

    assert to_rel_path(tmp_path, f) == "saúde/recibo médico final.txt"


def test_normalize_rel_converts_windows_separators():
    assert normalize_rel("saude\\recibo 1.pdf") == "saude/recibo 1.pdf"


def test_normalize_rel_strips_leading_dot_slash_and_slash():
    assert normalize_rel("./a/b.txt") == "a/b.txt"
    assert normalize_rel("/a/b.txt") == "a/b.txt"


@pytest.mark.parametrize("bad", ["../x.txt", "a/../../x", "ABS"])
def test_resolve_within_rejects_escape(tmp_path, bad):
    arg = str(tmp_path.parent / "x.txt") if bad == "ABS" else bad
    with pytest.raises(PathOutsideError):
        resolve_within(tmp_path, arg)


def test_resolve_within_accepts_path_inside(tmp_path):
    (tmp_path / "a").mkdir()

    resolved = resolve_within(tmp_path, "a/b.txt")

    assert resolved == (tmp_path / "a" / "b.txt").resolve()


def test_iter_files_skips_hidden_files_and_folders(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / ".oculto.txt").write_text("oculto", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "x.txt").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("b", encoding="utf-8")

    files = iter_files(tmp_path)

    rel_names = sorted(p.relative_to(tmp_path).as_posix() for p in files)
    assert rel_names == ["a.txt", "sub/b.txt"]


def test_iter_files_only_restricts_to_subfolder(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("b", encoding="utf-8")

    files = iter_files(tmp_path, only=tmp_path / "sub")

    rel_names = sorted(p.relative_to(tmp_path).as_posix() for p in files)
    assert rel_names == ["sub/b.txt"]
