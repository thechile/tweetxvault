"""Media download helpers."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from rich.console import Console

from tweetxvault.config import DEFAULT_USER_AGENT, AppConfig, XDGPaths
from tweetxvault.interactive import emit_status, progress_callback, status_printer
from tweetxvault.jobs import locked_archive_job
from tweetxvault.utils import utc_now

_CONTENT_TYPE_EXTENSIONS = {
    "image/gif": ".gif",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
}
_UPDATE_BATCH_SIZE = 100
_TRANSIENT_RETRY_DELAYS = (1.0, 3.0)
_TRANSIENT_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}


@dataclass(slots=True)
class MediaDownloadResult:
    processed: int = 0
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0


def _safe_media_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _content_extension(content_type: str | None, url: str) -> str:
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type in _CONTENT_TYPE_EXTENSIONS:
            return _CONTENT_TYPE_EXTENSIONS[base_type]
        guessed = mimetypes.guess_extension(base_type)
        if guessed:
            return ".jpg" if guessed == ".jpe" else guessed
    path = urlsplit(url).path
    suffix = Path(path).suffix.lower()
    return suffix or ".bin"


def _photo_download_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.netloc != "pbs.twimg.com":
        return url
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query["name"] = "orig"
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), ""))


def _asset_urls(row: dict[str, object]) -> list[str]:
    media_type = row.get("media_type")
    media_url = row.get("media_url")
    if not isinstance(media_url, str) or not media_url:
        return []
    if media_type == "photo":
        return [_photo_download_url(media_url)]

    candidates = [media_url]
    variants_raw = row.get("variants_json")
    if isinstance(variants_raw, str) and variants_raw:
        try:
            variants_raw = json.loads(variants_raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            variants_raw = []
    if isinstance(variants_raw, list):
        mp4_variants: list[tuple[int, str]] = []
        for variant in variants_raw:
            if not isinstance(variant, dict):
                continue
            url = variant.get("url")
            content_type = str(variant.get("content_type") or "").lower()
            if not isinstance(url, str) or not url:
                continue
            if content_type != "video/mp4" and ".mp4" not in urlsplit(url).path.lower():
                continue
            bitrate = variant.get("bitrate")
            mp4_variants.append((int(bitrate) if isinstance(bitrate, int) else 0, url))
        candidates.extend(url for _, url in sorted(mp4_variants, reverse=True))
    return list(dict.fromkeys(candidates))


def _poster_url(row: dict[str, object]) -> str | None:
    media_type = row.get("media_type")
    if media_type not in {"video", "animated_gif"}:
        return None
    thumbnail_url = row.get("thumbnail_url")
    return thumbnail_url if isinstance(thumbnail_url, str) and thumbnail_url else None


def _resolve_path(base_dir: Path, relative_path: str | None) -> Path | None:
    if not relative_path:
        return None
    return base_dir / relative_path


def _download_complete(row: dict[str, object], base_dir: Path) -> bool:
    if row.get("download_state") != "done":
        return False
    local_path = _resolve_path(base_dir, row.get("local_path"))
    if local_path is None or not local_path.exists():
        return False
    if row.get("media_type") not in {"video", "animated_gif"}:
        return True
    poster_path = _resolve_path(base_dir, row.get("thumbnail_local_path"))
    return poster_path is not None and poster_path.exists()


def _target_path(
    base_dir: Path, row: dict[str, object], *, url: str, suffix: str
) -> tuple[str, Path]:
    tweet_id = str(row.get("tweet_id") or "unknown")
    media_key = _safe_media_stem(str(row.get("media_key") or "media"))
    extension = _content_extension(None, url)
    relative = Path("media") / tweet_id / f"{media_key}{suffix}{extension}"
    return relative.as_posix(), base_dir / relative


async def _download_file_once(
    client: httpx.AsyncClient,
    *,
    url: str,
    destination: Path,
) -> tuple[Path, str, int, str | None]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    content_type: str | None = None
    file_hash = sha256()
    byte_size = 0
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=destination.parent,
        delete=False,
        prefix=f"{destination.name}.",
        suffix=".tmp",
    ) as handle:
        temp_path = Path(handle.name)
        try:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type")
                async for chunk in response.aiter_bytes():
                    handle.write(chunk)
                    file_hash.update(chunk)
                    byte_size += len(chunk)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
    final_destination = destination
    if content_type:
        extension = _content_extension(content_type, url)
        if destination.suffix.lower() != extension:
            final_destination = destination.with_suffix(extension)
    final_destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path.replace(final_destination)
    return final_destination, file_hash.hexdigest(), byte_size, content_type


def _transient_download_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _TRANSIENT_STATUS_CODES
    return isinstance(exc, httpx.TransportError)


async def _download_file(
    client: httpx.AsyncClient,
    *,
    url: str,
    destination: Path,
) -> tuple[Path, str, int, str | None]:
    for attempt in range(len(_TRANSIENT_RETRY_DELAYS) + 1):
        try:
            return await _download_file_once(client, url=url, destination=destination)
        except Exception as exc:
            if attempt >= len(_TRANSIENT_RETRY_DELAYS) or not _transient_download_error(exc):
                raise
            await asyncio.sleep(_TRANSIENT_RETRY_DELAYS[attempt])
    raise AssertionError("unreachable")


async def _download_asset(
    client: httpx.AsyncClient,
    *,
    row: dict[str, object],
    base_dir: Path,
) -> tuple[Path, str, int, str | None]:
    urls = _asset_urls(row)
    if not urls:
        raise ValueError("missing media download URL")
    for index, url in enumerate(urls):
        _, destination = _target_path(base_dir, row, url=url, suffix="")
        try:
            return await _download_file(client, url=url, destination=destination)
        except Exception:
            if index == len(urls) - 1:
                raise
    raise AssertionError("unreachable")


async def download_media(
    *,
    limit: int | None = None,
    photos_only: bool = False,
    retry_failed: bool = False,
    config: AppConfig | None = None,
    paths: XDGPaths | None = None,
    console: Console | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> MediaDownloadResult:
    console = console or Console(stderr=True)
    status = status_printer(console, "media download")
    async with locked_archive_job(config=config, paths=paths, console=console) as job:
        config = job.config
        paths = job.paths
        store = job.store
        states = {"pending"}
        if retry_failed:
            states.add("failed")
        media_types = {"photo"} if photos_only else None
        emit_status(status, "loading pending media rows")
        rows = store.list_media_rows(states=states, media_types=media_types, limit=limit)
        result = MediaDownloadResult()
        if not rows:
            emit_status(status, "no media rows pending download")
            return result
        filters: list[str] = []
        if photos_only:
            filters.append("photos only")
        if retry_failed:
            filters.append("including failed")
        filter_suffix = f" ({', '.join(filters)})" if filters else ""
        limit_suffix = "" if limit is None else f" (limit {limit})"
        emit_status(status, f"downloading {len(rows)} media rows{filter_suffix}{limit_suffix}")

        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=max(config.sync.timeout, 60.0),
            transport=transport,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        ) as client:
            pending_updates: list[dict[str, object]] = []

            def flush_updates() -> None:
                if not pending_updates:
                    return
                updates = pending_updates.copy()
                store.merge_rows(updates)
                job.mark_dirty(rows=len(updates), batches=1)
                pending_updates.clear()

            with progress_callback(
                console,
                label="media download",
                total=len(rows),
                unit="rows",
            ) as progress:
                for index, row in enumerate(rows, start=1):
                    try:
                        result.processed += 1
                        if _download_complete(row, paths.data_dir):
                            result.skipped += 1
                            continue

                        state = {
                            "local_path": row.get("local_path"),
                            "sha256": row.get("sha256"),
                            "byte_size": row.get("byte_size"),
                            "content_type": row.get("content_type"),
                            "thumbnail_local_path": row.get("thumbnail_local_path"),
                            "thumbnail_sha256": row.get("thumbnail_sha256"),
                            "thumbnail_byte_size": row.get("thumbnail_byte_size"),
                            "thumbnail_content_type": row.get("thumbnail_content_type"),
                        }
                        try:
                            final_path, file_hash, byte_size, content_type = await _download_asset(
                                client,
                                row=row,
                                base_dir=paths.data_dir,
                            )
                            state.update(
                                {
                                    "local_path": final_path.relative_to(paths.data_dir).as_posix(),
                                    "sha256": file_hash,
                                    "byte_size": byte_size,
                                    "content_type": content_type,
                                }
                            )

                            poster_url = _poster_url(row)
                            if poster_url:
                                _, poster_destination = _target_path(
                                    paths.data_dir,
                                    row,
                                    url=poster_url,
                                    suffix="-poster",
                                )
                                (
                                    poster_path,
                                    poster_hash,
                                    poster_size,
                                    poster_content_type,
                                ) = await _download_file(
                                    client,
                                    url=poster_url,
                                    destination=poster_destination,
                                )
                                state.update(
                                    {
                                        "thumbnail_local_path": poster_path.relative_to(
                                            paths.data_dir
                                        ).as_posix(),
                                        "thumbnail_sha256": poster_hash,
                                        "thumbnail_byte_size": poster_size,
                                        "thumbnail_content_type": poster_content_type,
                                    }
                                )

                            pending_updates.append(
                                store.build_media_download_update(
                                    row,
                                    download_state="done",
                                    local_path=state["local_path"],
                                    sha256=state["sha256"],
                                    byte_size=state["byte_size"],
                                    content_type=state["content_type"],
                                    thumbnail_local_path=state["thumbnail_local_path"],
                                    thumbnail_sha256=state["thumbnail_sha256"],
                                    thumbnail_byte_size=state["thumbnail_byte_size"],
                                    thumbnail_content_type=state["thumbnail_content_type"],
                                    downloaded_at=utc_now(),
                                    download_error=None,
                                )
                            )
                            result.downloaded += 1
                        except Exception as exc:
                            pending_updates.append(
                                store.build_media_download_update(
                                    row,
                                    download_state="failed",
                                    local_path=state["local_path"],
                                    sha256=state["sha256"],
                                    byte_size=state["byte_size"],
                                    content_type=state["content_type"],
                                    thumbnail_local_path=state["thumbnail_local_path"],
                                    thumbnail_sha256=state["thumbnail_sha256"],
                                    thumbnail_byte_size=state["thumbnail_byte_size"],
                                    thumbnail_content_type=state["thumbnail_content_type"],
                                    downloaded_at=row.get("downloaded_at") or None,
                                    download_error=str(exc),
                                )
                            )
                            result.failed += 1
                            if console:
                                console.print(
                                    f"media {row['row_key']}: failed ({exc})",
                                    highlight=False,
                                )
                        if len(pending_updates) >= _UPDATE_BATCH_SIZE:
                            flush_updates()
                    finally:
                        if progress is not None:
                            progress(index, len(rows))

            flush_updates()
        return result
