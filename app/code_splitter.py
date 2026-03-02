import logging

from app.chunker import chunk_text

logger = logging.getLogger(__name__)

# Overrides for extensions that don't match their tree-sitter key.
# Everything else (python, go, java, css, html, etc.) resolves automatically.
EXTENSION_OVERRIDES: dict[str, str] = {
    "js": "javascript",  "jsx": "javascript",  "ts": "typescript",
    "tsx": "tsx",         "cs": "csharp",        "cc": "cpp",
    "hpp": "cpp",         "h": "c",              "sh": "bash",
    "bash": "bash",       "yml": "yaml",         "tf": "hcl",
    "ex": "elixir",       "exs": "elixir",       "kt": "kotlin",
    "kts": "kotlin",      "rs": "rust",          "rb": "ruby",
    "r": "r",             "mm": "objc",          "pl": "perl",
    "pm": "perl",
}


def get_language_for_file(filename: str) -> str | None:
    """Resolve a tree-sitter language key from a filename.

    Tries the extension directly, then checks overrides.
    Returns None if no parser is available (caller should fall back).
    """
    dot = filename.rfind(".")
    if dot == -1:
        basename = filename.rsplit("/", 1)[-1].lower()
        candidate = {"makefile": "make", "dockerfile": "dockerfile",
                      "gemfile": "ruby", "rakefile": "ruby"}.get(basename)
        return _try_parser(candidate) if candidate else None

    ext = filename[dot + 1:].lower()
    if not ext:
        return None

    candidate = EXTENSION_OVERRIDES.get(ext, ext)
    return _try_parser(candidate)


def _try_parser(language: str) -> str | None:
    """Return the language key if tree-sitter can parse it, else None."""
    try:
        import tree_sitter_language_pack
        tree_sitter_language_pack.get_parser(language)
        return language
    except Exception:
        return None


def split_code(text: str, language: str) -> list[str]:
    """Split source code into AST-aware chunks using CodeSplitter.

    Falls back to the plain text chunker if parsing fails.
    """
    try:
        from llama_index.core.node_parser import CodeSplitter

        splitter = CodeSplitter(
            language=language,
            chunk_lines=40,
            chunk_lines_overlap=15,
            max_chars=1500,
        )
        chunks = [c.strip() for c in splitter.split_text(text) if c.strip()]

        if chunks:
            logger.info("CodeSplitter (%s): %d chunks", language, len(chunks))
            return chunks

    except Exception as exc:
        logger.warning("CodeSplitter failed for '%s', falling back: %s", language, exc)

    return chunk_text(text)
