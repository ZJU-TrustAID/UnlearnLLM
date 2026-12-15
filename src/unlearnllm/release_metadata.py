"""Backend-only TrustLLM release metadata client. No browser credentials forwarded."""
import json
import os
import re
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

COMPONENT = "unlearning"
SITE = "https://trustllm.trustaid.net"
PATHS = ("/api/check-update", "/api/changelog")


def trusted_origin(origin):
    allowed = os.environ.get("TRUSTLLM_UPDATE_ORIGINS", "").split(",")
    return bool(origin and origin in [value.strip().rstrip("/") for value in allowed])


def metadata(path, query, base=""):
    args = parse_qs(query)
    params = {"c": COMPONENT}
    if path == PATHS[0]:
        endpoint = "versions"
        for key, pattern in (("i", r"[A-Za-z0-9][A-Za-z0-9_.:-]{7,127}"), ("v", r"[A-Za-z0-9.+_-]{1,16}")):
            value = args.get(key, [""])[0]
            if value and not re.fullmatch(pattern, value):
                return 400, {"error": "INVALID_QUERY"}
            if value:
                params[key] = value
    elif path == PATHS[1]:
        endpoint = "changelog"
        for key in ("from", "to"):
            value = args.get(key, [""])[0]
            if not re.fullmatch(r"v?[0-9]{1,6}(?:\.[0-9]{1,6}){2}", value):
                return 400, {"error": "INVALID_QUERY"}
            params[key] = value
        params["lang"] = "en" if args.get("lang") == ["en"] else "zh"
    else:
        return 404, {"error": "UNKNOWN_PATH"}
    site = os.environ.get("TRUSTLLM_UPDATE_SITE") or base or SITE
    url = f"{site.rstrip('/')}/api/toolkit/{endpoint}/?{urlencode(params)}"
    try:
        req = Request(url, headers={"User-Agent": "TrustLLM-Update/2", "Accept": "application/json"})
        with urlopen(req, timeout=15) as response:
            data = json.loads(response.read(1048576))
    except HTTPError:
        return 502, {"error": "SITE_ERROR"}
    except (OSError, URLError) as exc:
        if isinstance(getattr(exc, "reason", exc), (TimeoutError, socket.timeout)):
            return 504, {"error": "SITE_TIMEOUT"}
        return 502, {"error": "SITE_UNREACHABLE"}
    except ValueError:
        return 502, {"error": "SITE_ERROR"}
    if not isinstance(data, dict):
        return 502, {"error": "SITE_ERROR"}
    if endpoint == "versions":
        value = data.get(COMPONENT)
        if not isinstance(value, str) or not re.fullmatch(r"v?[0-9]+(?:\.[0-9]+){2}", value):
            return 502, {"error": "MISSING_VERSION"}
        return 200, {COMPONENT: value}
    if not isinstance(data.get("changelog"), str) or not data["changelog"]:
        return 502, {"error": "SITE_ERROR"}
    return 200, data


def handle_metadata(handler):
    target = urlsplit(handler.path)
    if target.path not in PATHS:
        return False
    status, data = metadata(target.path, target.query)
    body = json.dumps(data).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)
    return True
