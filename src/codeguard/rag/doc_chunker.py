"""Documentation chunker for Markdown, ADRs, and OpenAPI specifications."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from codeguard.rag.models import RAGChunk

DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".mdx", ".yaml", ".yml", ".json"})

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def is_doc_file(file_path: str | Path) -> bool:
    """Return True if the file path is a supported documentation or OpenAPI spec file."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix in {".md", ".mdx"}:
        return True
    if suffix in {".yaml", ".yml"}:
        return True
    if suffix == ".json":
        lowered = path.name.lower()
        return "openapi" in lowered or "swagger" in lowered
    return False


def chunk_markdown(file_path: str | Path, content: str) -> list[RAGChunk]:
    """Split Markdown/ADR documents along ATX heading boundaries, keeping code fences intact."""
    path_str = str(file_path).replace("\\", "/")
    lines = content.splitlines()
    if not lines:
        return []

    sections: list[tuple[str, int, int, list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = Path(path_str).name
    current_start = 1
    current_lines: list[str] = []
    in_fence = False

    for line_no, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence

        heading_match = None if in_fence else _HEADING_RE.match(line)
        if heading_match:
            if any(item.strip() for item in current_lines):
                sections.append(
                    (current_title, current_start, line_no - 1, current_lines)
                )
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_title = " > ".join(item[1] for item in heading_stack)
            current_start = line_no
            current_lines = [line]
        else:
            current_lines.append(line)

    if any(item.strip() for item in current_lines):
        sections.append((current_title, current_start, len(lines), current_lines))

    return [
        RAGChunk.create(
            file_path=path_str,
            language="markdown",
            kind="doc_section",
            symbol_name=title,
            start_line=start_line,
            end_line=end_line,
            content="\n".join(sec_lines).strip(),
        )
        for title, start_line, end_line, sec_lines in sections
        if "\n".join(sec_lines).strip()
    ]


def _find_yaml_key_line(lines: list[str], key: str, start_from: int = 0) -> int:
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*:")
    for idx in range(start_from, len(lines)):
        if pattern.match(lines[idx]):
            return idx + 1
    return 1


def _chunk_openapi_data(
    path_str: str,
    data: dict[str, Any],
    raw_lines: list[str],
    language: str,
) -> list[RAGChunk]:
    chunks: list[RAGChunk] = []

    info = data.get("info")
    if isinstance(info, dict):
        info_yaml = yaml.safe_dump({"info": info}, sort_keys=False).strip()
        start_line = _find_yaml_key_line(raw_lines, "info")
        chunks.append(
            RAGChunk.create(
                file_path=path_str,
                language=language,
                kind="doc_section",
                symbol_name=f"info:{info.get('title', 'API')}",
                start_line=start_line,
                end_line=min(len(raw_lines), start_line + len(info_yaml.splitlines())),
                content=info_yaml,
            )
        )

    paths = data.get("paths")
    if isinstance(paths, dict):
        for route, methods in paths.items():
            if not isinstance(methods, dict):
                continue
            route_start = _find_yaml_key_line(raw_lines, str(route))
            for method, operation in methods.items():
                if method.startswith("x-") or not isinstance(operation, dict):
                    continue
                symbol = f"{str(method).upper()} {route}"
                op_text = yaml.safe_dump({route: {method: operation}}, sort_keys=False).strip()
                chunks.append(
                    RAGChunk.create(
                        file_path=path_str,
                        language=language,
                        kind="openapi_endpoint",
                        symbol_name=symbol,
                        start_line=route_start,
                        end_line=min(
                            len(raw_lines), route_start + max(1, len(op_text.splitlines()))
                        ),
                        content=op_text,
                    )
                )

    components = data.get("components")
    schemas = components.get("schemas") if isinstance(components, dict) else None
    if isinstance(schemas, dict):
        for schema_name, schema_def in schemas.items():
            schema_start = _find_yaml_key_line(raw_lines, str(schema_name))
            schema_text = yaml.safe_dump({schema_name: schema_def}, sort_keys=False).strip()
            chunks.append(
                RAGChunk.create(
                    file_path=path_str,
                    language=language,
                    kind="openapi_schema",
                    symbol_name=str(schema_name),
                    start_line=schema_start,
                    end_line=min(
                        len(raw_lines), schema_start + max(1, len(schema_text.splitlines()))
                    ),
                    content=schema_text,
                )
            )

    return chunks


def chunk_doc_file(file_path: str | Path, content: str) -> list[RAGChunk]:
    """Chunk a Markdown, ADR, YAML, or OpenAPI specification file."""
    path_str = str(file_path).replace("\\", "/")
    if not content.strip():
        return []

    suffix = Path(path_str).suffix.lower()
    if suffix in {".md", ".mdx"}:
        return chunk_markdown(path_str, content)

    raw_lines = content.splitlines()
    if suffix in {".yaml", ".yml", ".json"}:
        try:
            loaded = (
                json.loads(content)
                if suffix == ".json"
                else yaml.safe_load(content)
            )
        except (json.JSONDecodeError, yaml.YAMLError):
            loaded = None

        if isinstance(loaded, dict):
            if "openapi" in loaded or "swagger" in loaded:
                openapi_chunks = _chunk_openapi_data(
                    path_str, loaded, raw_lines, language="openapi"
                )
                if openapi_chunks:
                    return openapi_chunks

            # Generic structured YAML fallback per top-level key
            if suffix in {".yaml", ".yml"}:
                yaml_chunks: list[RAGChunk] = []
                for key, val in loaded.items():
                    key_str = str(key)
                    start_line = _find_yaml_key_line(raw_lines, key_str)
                    section_text = yaml.safe_dump({key: val}, sort_keys=False).strip()
                    yaml_chunks.append(
                        RAGChunk.create(
                            file_path=path_str,
                            language="yaml",
                            kind="doc_section",
                            symbol_name=key_str,
                            start_line=start_line,
                            end_line=min(
                                len(raw_lines), start_line + max(1, len(section_text.splitlines()))
                            ),
                            content=section_text,
                        )
                    )
                if yaml_chunks:
                    return yaml_chunks

    return [
        RAGChunk.create(
            file_path=path_str,
            language="text",
            kind="doc_section",
            symbol_name=Path(path_str).name,
            start_line=1,
            end_line=len(raw_lines),
            content=content.strip(),
        )
    ]
