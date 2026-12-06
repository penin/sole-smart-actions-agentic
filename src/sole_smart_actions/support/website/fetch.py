"""Safe fetching for the website monitor (Sole's official website only).

Every URL, including every redirect hop, must pass ``validate_url``:

* ``https`` only, no user name / password in the URL, default port only;
* the host must be on the allowlist exactly (``sole-fintech.com``, ``www.sole-fintech.com``), so no other domain,
  sub-domain trick (``sole-fintech.com.evil.example``) or IP literal is fetched;
* every address the host resolves to must be public (no private, loopback, link-local, reserved or multicast
  ranges), which blocks DNS-rebinding style access to local services;
* ``file:``, ``data:``, ``ftp:`` and other schemes are rejected.

Redirects are followed manually (each hop validated, at most ``max_redirects``); bodies are capped at ``max_bytes``;
requests time out; a delay between requests rate-limits the crawl. ``robots.txt`` is respected (``RobotsCache``).
``FixtureFetcher`` serves local files for repeatable tests and the labelled simulation, through the same validation.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import time
import urllib.robotparser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit


class UrlRejected(ValueError):
    pass


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int | None                   # HTTP status, or None when no response was received
    content_type: str = ""
    body: bytes = b""
    error: str | None = None             # timeout | connection | rejected:<why> | too_large | robots_disallowed ...

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.error is None

    @property
    def missing(self) -> bool:            # the page itself says it is gone (not a temporary outage)
        return self.status in (404, 410)

    @property
    def unavailable(self) -> bool:        # temporary: network problems, timeouts, server errors, rate limiting
        if self.error and not self.error.startswith("rejected") and self.error != "too_large":
            return True
        return self.status is not None and (self.status >= 500 or self.status == 429)


def normalize_url(url: str) -> str:
    p = urlsplit(url.strip())
    path = p.path or "/"
    return urlunsplit((p.scheme.lower(), (p.hostname or "").lower(), path, p.query, ""))


def _public_ip(addr: str) -> bool:
    ip = ipaddress.ip_address(addr)
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
                or ip.is_unspecified) and ip.is_global


def validate_url(url: str, allowed_domains, resolve: bool = True, resolver=socket.getaddrinfo) -> str:
    """Return the normalised URL or raise UrlRejected."""
    try:
        p = urlsplit(url.strip())
    except ValueError as exc:
        raise UrlRejected(f"unparseable URL ({exc})") from None
    if p.scheme != "https":
        raise UrlRejected(f"scheme '{p.scheme}' not allowed (https only)")
    if p.username or p.password:
        raise UrlRejected("credentials in URL")
    try:
        port = p.port
    except ValueError:
        raise UrlRejected("invalid port") from None
    if port not in (None, 443):
        raise UrlRejected(f"port {port} not allowed")
    host = (p.hostname or "").lower().rstrip(".")
    if not host:
        raise UrlRejected("no host")
    try:
        ipaddress.ip_address(host)
        raise UrlRejected("IP address hosts are not allowed")
    except ValueError:
        pass
    if host not in {d.lower() for d in allowed_domains}:
        raise UrlRejected(f"host '{host}' is not an approved Sole domain")
    if resolve:
        try:
            infos = resolver(host, 443, proto=socket.IPPROTO_TCP)
        except OSError as exc:
            raise UrlRejected(f"DNS lookup failed ({type(exc).__name__})") from None
        addrs = {i[4][0] for i in infos}
        if not addrs or not all(_public_ip(a.split("%")[0]) for a in addrs):
            raise UrlRejected("host resolves to a private or reserved address")
    return normalize_url(url)


class SafeFetcher:
    def __init__(self, allowed_domains, *, user_agent: str, timeout: float = 15, max_bytes: int = 5_000_000,
                 max_redirects: int = 5, delay: float = 2.0, client=None, sleep=time.sleep, resolver=socket.getaddrinfo):
        self.allowed = list(allowed_domains)
        self.user_agent, self.timeout, self.max_bytes = user_agent, timeout, max_bytes
        self.max_redirects, self.delay, self.sleep, self.resolver = max_redirects, delay, sleep, resolver
        self._client = client
        self._last = 0.0
        self.requests = 0

    def _http(self):
        if self._client is None:
            import httpx

            from ...agent.providers.base import tls_context    # OS trust store; verification stays on
            self._client = httpx.Client(follow_redirects=False, timeout=self.timeout, verify=tls_context(),
                                        headers={"User-Agent": self.user_agent, "Accept": "text/html,application/pdf,"
                                                 "application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.1"})
        return self._client

    def _wait(self):
        gap = time.monotonic() - self._last
        if self._last and gap < self.delay:
            self.sleep(self.delay - gap)
        self._last = time.monotonic()

    def fetch(self, url: str) -> FetchResult:
        try:
            current = validate_url(url, self.allowed, resolver=self.resolver)
        except UrlRejected as exc:
            return FetchResult(url, url, None, error=f"rejected: {exc}")
        import httpx
        for _ in range(self.max_redirects + 1):
            self._wait()
            self.requests += 1
            try:
                with self._http().stream("GET", current) as r:
                    if r.status_code in (301, 302, 303, 307, 308):
                        loc = r.headers.get("location")
                        if not loc:
                            return FetchResult(url, current, r.status_code, error="redirect without location")
                        try:
                            current = validate_url(urljoin(current, loc), self.allowed, resolver=self.resolver)
                        except UrlRejected as exc:
                            return FetchResult(url, current, r.status_code, error=f"rejected: redirect {exc}")
                        continue
                    size = int(r.headers.get("content-length") or 0)
                    if size > self.max_bytes:
                        return FetchResult(url, current, r.status_code, error="too_large")
                    body = b""
                    for chunk in r.iter_bytes():
                        body += chunk
                        if len(body) > self.max_bytes:
                            return FetchResult(url, current, r.status_code, error="too_large")
                    return FetchResult(url, current, r.status_code, r.headers.get("content-type", ""), body)
            except httpx.TimeoutException:
                return FetchResult(url, current, None, error="timeout")
            except httpx.HTTPError as exc:
                return FetchResult(url, current, None, error=f"connection: {type(exc).__name__}")
        return FetchResult(url, current, None, error="too_many_redirects")


class FixtureFetcher:
    """Serves a local folder as if it were the website (tests and the clearly labelled simulation).

    ``manifest.json`` maps absolute https URLs to files (or to {"status": 404} / {"status": 503} / {"redirect": url})."""

    def __init__(self, folder: str | Path, allowed_domains):
        self.folder = Path(folder)
        self.allowed = list(allowed_domains)
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.requests = 0

    def fetch(self, url: str) -> FetchResult:
        try:
            current = validate_url(url, self.allowed, resolve=False)
        except UrlRejected as exc:
            return FetchResult(url, url, None, error=f"rejected: {exc}")
        for _ in range(6):
            self.requests += 1
            entry = self.manifest.get(current)
            if entry is None:
                return FetchResult(url, current, 404)
            if isinstance(entry, dict) and "redirect" in entry:
                try:
                    current = validate_url(urljoin(current, entry["redirect"]), self.allowed, resolve=False)
                except UrlRejected as exc:
                    return FetchResult(url, current, 302, error=f"rejected: redirect {exc}")
                continue
            if isinstance(entry, dict) and "status" in entry:
                code = int(entry["status"])
                return FetchResult(url, current, code if code != 0 else None,
                                   error="connection: simulated outage" if code in (0,) else None)
            path = (self.folder / entry).resolve()
            if self.folder.resolve() not in path.parents:
                return FetchResult(url, current, None, error="rejected: fixture outside folder")
            ctype = "application/pdf" if path.suffix == ".pdf" else "application/xml" if path.suffix == ".xml" else \
                "text/plain" if path.suffix == ".txt" else "text/html; charset=utf-8"
            return FetchResult(url, current, 200, ctype, path.read_bytes())
        return FetchResult(url, current, None, error="too_many_redirects")


class RobotsCache:
    """robots.txt per host. Missing (404) -> allowed; unreachable -> not allowed for this run (be conservative)."""

    def __init__(self, fetcher, user_agent: str):
        self.fetcher, self.user_agent = fetcher, user_agent
        self._parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self.sitemaps: dict[str, list[str]] = {}

    def allowed(self, url: str) -> tuple[bool, str]:
        p = urlsplit(url)
        base = f"{p.scheme}://{p.hostname}"
        if base not in self._parsers:
            res = self.fetcher.fetch(base + "/robots.txt")
            if res.ok:
                rp = urllib.robotparser.RobotFileParser()
                lines = res.body.decode("utf-8", "replace").splitlines()
                rp.parse(lines)
                self._parsers[base] = rp
                self.sitemaps[base] = [ln.split(":", 1)[1].strip() for ln in lines if ln.lower().startswith("sitemap:")]
            elif res.missing:
                self._parsers[base] = None              # no robots.txt: crawling allowed
                self.sitemaps[base] = []
            else:
                self._parsers[base] = False             # type: ignore[assignment]  unreachable: skip host this run
                self.sitemaps[base] = []
        rp = self._parsers[base]
        if rp is False:
            return False, "robots.txt unreachable (host skipped this run)"
        if rp is None:
            return True, "no robots.txt"
        ok = rp.can_fetch(self.user_agent, url)
        return ok, "allowed by robots.txt" if ok else "disallowed by robots.txt"
