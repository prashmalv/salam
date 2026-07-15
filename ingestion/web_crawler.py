"""Polite, same-domain web crawler for MSME portals / scheme pages.

- Stays within the seed domains (won't wander the whole internet).
- Respects a configurable delay between requests.
- Extracts clean main-content text with trafilatura, falls back to BS4.

Configure seed URLs in SEED_URLS or pass them to crawl().
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, Iterator, List, Set
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from config.logging_config import get_logger
from config.settings import settings

log = get_logger("msme-slm.ingest.web")

# ------------------------------------------------------------------
#  EDIT THIS: the MSME websites you are allowed to crawl.
# ------------------------------------------------------------------
SEED_URLS: List[str] = [
    # "https://msme.gov.in/",
    # "https://champions.gov.in/",
]

HEADERS = {"User-Agent": "MSME-SLM-Ingest/1.0 (+internal government use)"}


def _clean_text(html: str, url: str) -> str:
    try:
        import trafilatura

        extracted = trafilatura.extract(html, url=url, include_comments=False)
        if extracted:
            return extracted
    except Exception:  # noqa: BLE001
        pass
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def _same_domain(url: str, allowed: Set[str]) -> bool:
    return urlparse(url).netloc in allowed


def _robots_ok(url: str, cache: Dict[str, RobotFileParser]) -> bool:
    netloc = urlparse(url).netloc
    if netloc not in cache:
        rp = RobotFileParser()
        rp.set_url(f"{urlparse(url).scheme}://{netloc}/robots.txt")
        try:
            rp.read()
        except Exception:  # noqa: BLE001
            rp = None  # type: ignore
        cache[netloc] = rp  # type: ignore
    rp = cache[netloc]
    return True if rp is None else rp.can_fetch(HEADERS["User-Agent"], url)


def crawl(seeds: List[str] | None = None, max_pages: int | None = None) -> Iterator[Dict[str, Any]]:
    seeds = seeds or SEED_URLS
    max_pages = max_pages or settings.crawl_max_pages
    if not seeds:
        log.warning("No SEED_URLS configured — nothing to crawl.")
        return

    allowed = {urlparse(s).netloc for s in seeds}
    seen: Set[str] = set()
    queue: deque[str] = deque(urldefrag(s)[0] for s in seeds)
    robots_cache: Dict[str, RobotFileParser] = {}
    count = 0

    with httpx.Client(headers=HEADERS, timeout=20, follow_redirects=True) as client:
        while queue and count < max_pages:
            url = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            if not _robots_ok(url, robots_cache):
                log.info("robots.txt disallows %s", url)
                continue
            try:
                resp = client.get(url)
                if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
                    continue
            except Exception as e:  # noqa: BLE001
                log.warning("Fetch failed %s: %s", url, e)
                continue

            html = resp.text
            text = _clean_text(html, url)
            count += 1
            if text.strip():
                soup = BeautifulSoup(html, "lxml")
                title = (soup.title.string.strip() if soup.title and soup.title.string else url)
                log.info("[%d/%d] crawled %s", count, max_pages, url)
                yield {
                    "source_type": "web",
                    "source_id": url,
                    "title": title,
                    "content": text,
                    "metadata": {"url": url},
                }

            # enqueue same-domain links
            for a in BeautifulSoup(html, "lxml").find_all("a", href=True):
                nxt = urldefrag(urljoin(url, a["href"]))[0]
                if nxt not in seen and _same_domain(nxt, allowed):
                    queue.append(nxt)

            time.sleep(settings.crawl_delay_seconds)
