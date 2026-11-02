import re
from pathlib import Path

from schemas import Chunk


def read_documents(docs_dir: Path) -> list[tuple[Path, str]]:
    """按文件名排序读取 Markdown/文本，保证每次索引顺序一致。"""
    paths = sorted([*docs_dir.glob("*.md"), *docs_dir.glob("*.txt")])
    documents: list[tuple[Path, str]] = []
    for path in paths:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append((path, text))
    if not documents:
        raise ValueError(f"知识库为空：{docs_dir}")
    return documents


def split_document(path: Path, text: str, size: int, overlap: int) -> list[Chunk]:
    """先按空行分段；过长段落再用带重叠的字符窗口切分。"""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("必须满足 size > 0 且 0 <= overlap < size")

    chunks: list[Chunk] = []
    section_title = path.stem
    section_lines: list[str] = []
    paragraph_no = 0

    def emit_section() -> None:
        nonlocal paragraph_no, section_lines
        if not section_lines:
            return
        paragraph = "\n".join(section_lines).strip()
        section_lines = []
        if not paragraph:
            return
        paragraph_no += 1

        if len(paragraph) <= size:
            chunks.append(Chunk(
                chunk_id=f"{path.stem}-p{paragraph_no:02d}-w01",
                source=path.name,
                title=section_title,
                paragraph=paragraph_no,
                char_start=0,
                char_end=len(paragraph),
                text=paragraph,
            ))
            return

        for window_no, start in enumerate(
            range(0, len(paragraph), size - overlap), start=1
        ):
            piece = paragraph[start:start + size].strip()
            if not piece:
                continue
            end = min(start + size, len(paragraph))
            chunks.append(Chunk(
                chunk_id=f"{path.stem}-p{paragraph_no:02d}-w{window_no:02d}",
                source=path.name,
                title=section_title,
                paragraph=paragraph_no,
                char_start=start,
                char_end=end,
                text=piece,
            ))
            if start + size >= len(paragraph):
                break

    for raw in re.split(r"\n\s*\n", text):
        part = raw.strip()
        if not part:
            continue
        if part.startswith("# ") and not part.startswith("## "):
            emit_section()
            section_title = part[2:].strip() or path.stem
            continue
        if part.startswith("## "):
            emit_section()
            section_title = part[3:].strip() or section_title
            section_lines = [part]
            continue
        section_lines.append(part)

    emit_section()
    return chunks


def load_chunks(docs_dir: Path, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, text in read_documents(docs_dir):
        chunks.extend(split_document(path, text, size, overlap))
    return chunks