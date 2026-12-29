from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "igsh",
    "igshid",
    "fbclid",
    "si",
}


def normalize_source_url(raw: str) -> str:
    parsed = urlparse(raw.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme}")
    if parsed.username or parsed.password:
        raise ValueError("credential-bearing URLs are forbidden")
    kept = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    ]
    clean = parsed._replace(query=urlencode(kept), fragment="")
    return urlunparse(clean)


def classify_instagram_url(url: str) -> tuple[str, str | None]:
    """Return (kind, shortcode) where kind is 'reel', 'post', or 'unknown'."""
    parsed = urlparse(url)
    segs = [s for s in parsed.path.split("/") if s]
    if len(segs) >= 2 and segs[0] in ("reel", "reels"):
        return "reel", segs[1]
    if len(segs) >= 2 and segs[0] == "p":
        return "post", segs[1]
    return "unknown", None
