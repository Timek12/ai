import logging
from urllib.parse import urlparse

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# File extensions to ingest.
TEXT_EXTENSIONS = {
    # Code
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".cc",
    ".h", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt",
    ".kts", ".scala", ".lua", ".r", ".dart", ".ex", ".exs", ".zig",
    ".nim", ".jl", ".pl", ".pm", ".hs", ".erl", ".elm", ".clj",
    ".v", ".d", ".mm", ".m",
    # Shell
    ".sh", ".bash", ".fish", ".ps1",
    # Markup / data / config
    ".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml",
    ".cfg", ".ini", ".html", ".css", ".scss", ".sql", ".xml",
    ".graphql", ".proto", ".hcl", ".tf",
    # Build
    ".makefile", ".dockerfile",
}

# Directories to skip.
SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", "vendor", "dist", "build",
    ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", "target",
    ".next", ".nuxt", "coverage", "eggs", "*.egg-info",
}


def parse_github_url(url: str) -> tuple[str, str]:
    """Extract (owner, repo) from a GitHub URL."""
    parsed = urlparse(url.strip().rstrip("/"))
    parts = [p for p in parsed.path.strip("/").split("/") if p]

    if len(parts) < 2:
        raise ValueError(
            f"Cannot parse owner/repo from: {url}. "
            "Expected: https://github.com/owner/repo"
        )

    return parts[0], parts[1].removesuffix(".git")


async def fetch_repo_files(
    owner: str, repo: str, branch: str | None = None, path: str = "",
) -> list[dict]:
    """Recursively fetch text files from a public GitHub repo."""
    headers = {"Accept": "application/vnd.github.v3+json"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"

    params = {}
    if branch:
        params["ref"] = branch

    files: list[dict] = []
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        await _walk_contents(client, owner, repo, path, params, headers, files)

    return files


async def _walk_contents(
    client: httpx.AsyncClient,
    owner: str, repo: str, path: str,
    params: dict, headers: dict, acc: list[dict],
) -> None:
    """Recursively walk the GitHub Contents API, collecting text files."""
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
    response = await client.get(url, params=params, headers=headers)

    if response.status_code == 404:
        raise ValueError(f"Not found: {owner}/{repo}/{path}")
    if response.status_code == 403:
        raise ValueError("GitHub rate limit exceeded. Set GITHUB_TOKEN in .env.")
    response.raise_for_status()

    items = response.json()
    if isinstance(items, dict):
        items = [items]

    for item in items:
        name = item.get("name", "")
        item_type = item.get("type", "")
        item_path = item.get("path", "")
        size = item.get("size", 0)

        if item_type == "dir":
            if name in SKIP_DIRS or name.startswith("."):
                continue
            await _walk_contents(client, owner, repo, item_path, params, headers, acc)
            continue

        if item_type != "file":
            continue

        ext = _file_extension(name)
        if ext not in TEXT_EXTENSIONS:
            continue

        if size > settings.github_max_file_size:
            logger.debug("Skipping large file (%d bytes): %s", size, item_path)
            continue

        download_url = item.get("download_url")
        if not download_url:
            continue

        content_resp = await client.get(download_url)
        if content_resp.status_code != 200:
            logger.warning("Failed to download %s (HTTP %d)", item_path, content_resp.status_code)
            continue

        try:
            text = content_resp.text
        except Exception:
            logger.warning("Could not decode %s, skipping", item_path)
            continue

        if text.strip():
            acc.append({"path": item_path, "content": text})
            logger.info("Fetched %s (%d chars)", item_path, len(text))


def _file_extension(filename: str) -> str:
    """Return the lowercased file extension including the dot."""
    dot = filename.rfind(".")
    if dot == -1:
        lower = filename.lower()
        if lower in ("makefile", "dockerfile", "rakefile", "gemfile"):
            return f".{lower}"
        return ""
    return filename[dot:].lower()
