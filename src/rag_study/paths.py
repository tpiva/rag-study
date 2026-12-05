import unicodedata
from pathlib import Path


class PathOutsideError(ValueError):
    """Raised when a path would resolve to somewhere outside docs_dir."""


def normalize_rel(value: str) -> str:
    """Normalize a relative path string: Windows separators, NFC, no leading ./ or /."""
    value = value.replace("\\", "/")
    value = unicodedata.normalize("NFC", value)
    while value.startswith("./"):
        value = value[2:]
    return value.lstrip("/")


def to_rel_path(docs_dir: Path, file: Path) -> str:
    """Express `file` as a normalized, POSIX-style path relative to docs_dir."""
    rel = file.relative_to(docs_dir)
    return normalize_rel(str(rel))


def resolve_within(docs_dir: Path, rel_or_abs: str | Path) -> Path:
    """Resolve rel_or_abs against docs_dir, rejecting anything that escapes it."""
    base = docs_dir.resolve()
    candidate = Path(rel_or_abs)

    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (base / normalize_rel(str(candidate))).resolve()

    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise PathOutsideError(f"Path escapes docs_dir: {rel_or_abs!r}") from exc

    return resolved


def _is_hidden(rel_parts: tuple[str, ...]) -> bool:
    return any(part.startswith(".") for part in rel_parts)


def iter_files(docs_dir: Path, only: Path | None = None) -> list[Path]:
    """List every non-hidden file under docs_dir (or under `only`, if given), sorted."""
    search_root = only if only is not None else docs_dir
    files = [
        path
        for path in search_root.rglob("*")
        if path.is_file() and not _is_hidden(path.relative_to(docs_dir).parts)
    ]
    return sorted(files)
