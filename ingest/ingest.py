from pathlib import Path
import os
import json
import re
import faiss
import numpy as np

from ingest.chunker import chunk_markdown
from ingest.embed import embed_texts
from config import Config


REPO_DIR = Path(os.getenv("NOTES_REPO_DIR", "/Users/paul/RepoLund"))
_WEEK_RE = re.compile(r"^week_(\d+)\.qmd$", re.IGNORECASE)


def parse_week_from_filename(path: Path) -> int:
    m = _WEEK_RE.match(path.name)
    if not m:
        return 0
    try:
        return int(m.group(1))
    except ValueError:
        return 0


def collect_files() -> list[Path]:
    files: list[Path] = []
    
    # 1) root index.qmd
    idx = REPO_DIR / "index.qmd"
    if idx.exists():
        files.append(idx)

    # Added to allow for quick and dirty file ingests without structure around it 
    # 1a) root QMD files (*.qmd)
    files.extend(sorted(REPO_DIR.glob("*.qmd")))

    # 1b) root markdown files (*.md)
    files.extend(sorted(REPO_DIR.glob("*.md")))

    # 2) wrappers in /pages
    pages_dir = REPO_DIR / "pages"
    if pages_dir.exists():
        files.extend(sorted(pages_dir.glob("*.qmd")))

    # 3) actual content in /_includes/**/*.md (recursive)
    inc = REPO_DIR / "_includes"
    if inc.exists():
        files.extend(sorted(inc.rglob("*.md")))

    # De-duplicate while preserving order
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in files:
        if p in seen:
            continue
        seen.add(p)
        uniq.append(p)
    return uniq


def debug_list_repo_files(repo_dir: Path) -> None:
    print(f"[ingest] Debug listing for {repo_dir}:")
    if not repo_dir.exists():
        print("[ingest] REPO_DIR does not exist.")
        return

    print("[ingest] Top-level entries:")
    for p in sorted(repo_dir.iterdir()):
        suffix = "/" if p.is_dir() else ""
        print(f" - {p.name}{suffix}")

    md_files = sorted(repo_dir.rglob("*.md"))
    qmd_files = sorted(repo_dir.rglob("*.qmd"))

    print(f"[ingest] *.md files found: {len(md_files)}")
    for p in md_files:
        print(f" - {p}")
    print(f"[ingest] *.qmd files found: {len(qmd_files)}")
    for p in qmd_files:
        print(f" - {p}")


def main():
    Config.validate()

    out_dir = Path(Config.VECTOR_DB_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = collect_files()
    print(f"[ingest] Ingesting {len(files)} files")
    if not files:
        debug_list_repo_files(REPO_DIR)
        raise RuntimeError(f"No files found under {REPO_DIR}. Check repo layout / paths.")

    all_chunks = []
    for f in files:
        week = parse_week_from_filename(f)
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = f.read_text(encoding="utf-8", errors="replace")

        rel = str(f.relative_to(REPO_DIR))
        chunks = chunk_markdown(text, source_path=rel)
        for c in chunks:
            c["week"] = week
        # Filter out tiny chunks
        chunks = [c for c in chunks if len(c["text"].strip()) >= 50]
        all_chunks.extend(chunks)

    if not all_chunks:
        raise RuntimeError("No chunks produced (after filtering).")

    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, str(out_dir / "index.faiss"))
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    with open(out_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump({
            "repo_dir": str(REPO_DIR),
            "files_indexed": [str(p.relative_to(REPO_DIR)) for p in files],
            "chunks": len(all_chunks),
            "embedding_dim": dim,
        }, f, ensure_ascii=False, indent=2)

    print(f"[ingest] files: {len(files)} | chunks: {len(all_chunks)} | dim: {dim}")
    print(f"[ingest] wrote: {out_dir / 'index.faiss'}")
    print(f"[ingest] wrote: {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
