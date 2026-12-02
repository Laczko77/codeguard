"""Tree-sitter semantic AST chunker for Python, JS/TS, Java/Kotlin, and C#."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import tree_sitter_c_sharp
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_kotlin
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from codeguard.rag.models import ChunkKind, RAGChunk

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".cs": "csharp",
}

_CONTAINER_NODE_KINDS: dict[str, ChunkKind] = {
    "class_definition": "class",
    "class_declaration": "class",
    "object_declaration": "class",
    "struct_declaration": "class",
    "record_declaration": "class",
    "interface_declaration": "interface",
    "type_alias_declaration": "interface",
    "enum_declaration": "enum",
}

_CALLABLE_NODE_KINDS: frozenset[str] = frozenset(
    {
        "function_definition",
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "method_declaration",
        "constructor_declaration",
    }
)

_FALLBACK_MAX_LINES = 120


@lru_cache(maxsize=8)
def _get_parser(language: str) -> Parser:
    lang_map: dict[str, Any] = {
        "python": tree_sitter_python.language(),
        "javascript": tree_sitter_javascript.language(),
        "typescript": tree_sitter_typescript.language_typescript(),
        "tsx": tree_sitter_typescript.language_tsx(),
        "java": tree_sitter_java.language(),
        "kotlin": tree_sitter_kotlin.language(),
        "csharp": tree_sitter_c_sharp.language(),
    }
    if language not in lang_map:
        raise ValueError(f"Unsupported AST language: {language}")
    return Parser(Language(lang_map[language]))


def detect_code_language(file_path: str | Path) -> str | None:
    """Return the normalized AST language name for a file path, or None if unsupported."""
    suffix = Path(file_path).suffix.lower()
    return EXTENSION_TO_LANGUAGE.get(suffix)


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_identifier_name(node: Node, source_bytes: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(source_bytes, name_node).strip()

    for child in node.children:
        if child.type in {
            "identifier",
            "simple_identifier",
            "type_identifier",
            "property_identifier",
        }:
            return _node_text(source_bytes, child).strip()
    return None


def _is_kotlin_interface(node: Node, source_bytes: bytes) -> bool:
    if node.type != "class_declaration":
        return False
    for child in node.children:
        if not child.is_named and _node_text(source_bytes, child).strip() == "interface":
            return True
    return False


def _is_top_level_js_arrow_export(node: Node) -> tuple[bool, str | None, Node]:
    """Detect `const foo = () => ...` / `export const foo = async () => ...`."""
    target = node
    if target.type == "export_statement":
        for child in target.children:
            if child.type in {"lexical_declaration", "variable_declaration"}:
                target = child
                break
        else:
            return False, None, node

    if target.type not in {"lexical_declaration", "variable_declaration"}:
        return False, None, node

    for child in target.children:
        if child.type == "variable_declarator":
            value = child.child_by_field_name("value")
            name = child.child_by_field_name("name")
            if value is not None and value.type in {"arrow_function", "function_expression"}:
                return True, name.text.decode("utf-8") if name and name.text else None, node
    return False, None, node


def _chunk_fallback_module(file_path: str, language: str, content: str) -> list[RAGChunk]:
    lines = content.splitlines()
    if not lines:
        return []
    chunks: list[RAGChunk] = []
    for idx in range(0, len(lines), _FALLBACK_MAX_LINES):
        slice_lines = lines[idx : idx + _FALLBACK_MAX_LINES]
        start_line = idx + 1
        end_line = idx + len(slice_lines)
        part_suffix = "" if idx == 0 else f"#part{idx // _FALLBACK_MAX_LINES + 1}"
        chunks.append(
            RAGChunk.create(
                file_path=file_path,
                language=language,
                kind="module",
                symbol_name=f"{Path(file_path).name}{part_suffix}",
                start_line=start_line,
                end_line=end_line,
                content="\n".join(slice_lines),
            )
        )
    return chunks


def chunk_code_file(file_path: str | Path, content: str) -> list[RAGChunk]:
    """Parse source code with Tree-sitter and split into semantic AST chunks."""
    path_str = str(file_path).replace("\\", "/")
    language = detect_code_language(path_str)
    if language is None or not content.strip():
        return []

    source_bytes = content.encode("utf-8")
    parser = _get_parser(language)
    tree = parser.parse(source_bytes)

    chunks: list[RAGChunk] = []
    seen_spans: set[tuple[int, int, str]] = set()

    def add_chunk(
        *,
        node: Node,
        kind: ChunkKind,
        symbol_name: str,
        parent_symbol: str | None,
    ) -> None:
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        span_key = (start_line, end_line, symbol_name)
        if span_key in seen_spans:
            return
        text = _node_text(source_bytes, node).strip()
        if not text:
            return
        seen_spans.add(span_key)
        chunks.append(
            RAGChunk.create(
                file_path=path_str,
                language=language,
                kind=kind,
                symbol_name=symbol_name,
                parent_symbol=parent_symbol,
                start_line=start_line,
                end_line=end_line,
                content=text,
            )
        )

    def visit(node: Node, parent_symbol: str | None = None) -> None:
        # Handle Python decorated definitions as a single unit including decorators.
        if node.type == "decorated_definition":
            inner = node.child_by_field_name("definition")
            if inner is not None:
                inner_name = _extract_identifier_name(inner, source_bytes) or "<anonymous>"
                if inner.type in _CONTAINER_NODE_KINDS:
                    add_chunk(
                        node=node,
                        kind=_CONTAINER_NODE_KINDS[inner.type],
                        symbol_name=inner_name,
                        parent_symbol=parent_symbol,
                    )
                    for child in inner.children:
                        visit(child, parent_symbol=inner_name)
                    return
                if inner.type in _CALLABLE_NODE_KINDS:
                    kind: ChunkKind = "method" if parent_symbol else "function"
                    add_chunk(
                        node=node,
                        kind=kind,
                        symbol_name=inner_name,
                        parent_symbol=parent_symbol,
                    )
                    return

        # Handle JS/TS top-level `const fn = () => ...` / `export const fn = ...`
        if parent_symbol is None and language in {"javascript", "typescript", "tsx"}:
            is_arrow, arrow_name, span_node = _is_top_level_js_arrow_export(node)
            if is_arrow:
                add_chunk(
                    node=span_node,
                    kind="function",
                    symbol_name=arrow_name or "<anonymous>",
                    parent_symbol=None,
                )
                return

        if node.type in _CONTAINER_NODE_KINDS:
            name = _extract_identifier_name(node, source_bytes) or "<anonymous>"
            kind = (
                "interface"
                if language == "kotlin" and _is_kotlin_interface(node, source_bytes)
                else _CONTAINER_NODE_KINDS[node.type]
            )
            add_chunk(
                node=node,
                kind=kind,
                symbol_name=name,
                parent_symbol=parent_symbol,
            )
            for child in node.children:
                visit(child, parent_symbol=name)
            return

        if node.type in _CALLABLE_NODE_KINDS:
            name = _extract_identifier_name(node, source_bytes) or "<anonymous>"
            kind = "method" if parent_symbol else "function"
            add_chunk(
                node=node,
                kind=kind,
                symbol_name=name,
                parent_symbol=parent_symbol,
            )
            return

        for child in node.children:
            visit(child, parent_symbol=parent_symbol)

    visit(tree.root_node, parent_symbol=None)

    if not chunks:
        return _chunk_fallback_module(path_str, language, content)

    return chunks
