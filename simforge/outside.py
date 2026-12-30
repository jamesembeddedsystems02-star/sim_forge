"""Data from outside: building heights from OpenStreetMap, and tables from Kaggle or the web.

Map data is (c) OpenStreetMap contributors, ODbL. The public servers are shared and free, so
requests are cached and at most one per second is sent. Read their rules before heavy use:
https://operations.osmfoundation.org/policies/nominatim/ and
https://wiki.openstreetmap.org/wiki/Overpass_API. Set SIMFORGE_NOMINATIM and
SIMFORGE_OVERPASS to use your own servers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from .history import path as history_path

AGENT = "SimForge/0.3 (+https://github.com/jamesembeddedsystems02-star/sim_forge)"
FLOOR_HEIGHT = 3.2  # metres, used when only the number of floors is known
ATTRIBUTION = "(c) OpenStreetMap contributors"
_turn, _last = threading.Lock(), 0.0


def fetch(url: str, form: dict) -> object:
    """POST a query for JSON, politely: cached for 30 days and at most one per second."""
    global _last
    key = hashlib.sha256((url + json.dumps(form, sort_keys=True)).encode()).hexdigest()[:24]
    saved = history_path().parent / "maps" / f"{key}.json"
    if saved.exists() and time.time() - saved.stat().st_mtime < 30 * 86400:
        return json.loads(saved.read_text("utf-8"))
    query = urllib.parse.urlencode(form)
    get = url.endswith("/search")
    request = urllib.request.Request(f"{url}?{query}" if get else url,
                                     None if get else query.encode(), {"User-Agent": AGENT})
    with _turn:
        time.sleep(max(0.0, _last + 1 - time.monotonic()))
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.load(response)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"the map server did not answer: {exc}") from None
        finally:
            _last = time.monotonic()
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(data), "utf-8")
    return data


def locate(place) -> tuple[float, float, str]:
    """Latitude, longitude and full name of a place name, or of a (lat, lon) pair."""
    if isinstance(place, str) and (m := re.fullmatch(
            r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", place)):
        place = (float(m[1]), float(m[2]))
    if not isinstance(place, str):
        lat, lon = map(float, place)
        if not (-85 <= lat <= 85 and -180 <= lon <= 180):
            raise ValueError("latitude must be within 85 and longitude within 180 degrees")
        return lat, lon, f"{lat:.5f}, {lon:.5f}"
    server = os.environ.get("SIMFORGE_NOMINATIM", "https://nominatim.openstreetmap.org")
    found = fetch(server + "/search", {"q": place, "format": "jsonv2", "limit": 1})
    if not found:
        raise ValueError(f"no place called {place!r} was found")
    return float(found[0]["lat"]), float(found[0]["lon"]), found[0]["display_name"]


def metres(text) -> float | None:
    """Read an OpenStreetMap height such as 56, 56 m, 184 ft or 12'6"."""
    text = str(text or "").strip().lower().replace(",", ".")
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m|metres?|meters?)?", text):
        return float(m[1])
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:ft|feet|')\s*(?:(\d+(?:\.\d+)?)\s*(?:in|\"))?", text):
        return round((float(m[1]) + float(m[2] or 0) / 12) * 0.3048, 2)
    return None


def buildings(place, radius: float = 300) -> dict:
    """Buildings and towers around a place, tallest first, with where each height is from."""
    if not 10 <= radius <= 1500:
        raise ValueError("radius must be between 10 and 1500 metres")
    lat, lon, name = locate(place)
    around = f"(around:{radius:g},{lat:.6f},{lon:.6f})"
    query = (f'[out:json][timeout:50];(way["building"]{around};relation["building"]{around};'
             f'nwr["man_made"~"^(tower|chimney|mast)$"]{around};);out tags geom;')
    server = os.environ.get("SIMFORGE_OVERPASS", "https://overpass-api.de/api/interpreter")
    found = []
    for item in fetch(server, {"data": query})["elements"]:
        tags = item.get("tags", {})
        rings = ([item["geometry"]] if "geometry" in item else
                 [m["geometry"] for m in item.get("members", ())
                  if m.get("role") == "outer" and "geometry" in m])
        if "lat" in item:  # a tower drawn as a single point: show it 4 m wide
            rings = [[{"lat": item["lat"] + a / 111320, "lon": item["lon"] + b / (
                111320 * np.cos(np.radians(lat)))} for a, b in ((-2, -2), (-2, 2), (2, 2), (2, -2))]]
        height, floors = metres(tags.get("height")), metres(tags.get("building:levels"))
        source = "measured" if height else "from floors" if floors else "unknown"
        for ring in rings:
            found.append({
                "name": tags.get("name:en") or tags.get("name") or "",
                "height_m": height or (floors * FLOOR_HEIGHT if floors else None),
                "height_source": source,
                "outline": [(round((p["lon"] - lon) * 111320 * float(np.cos(np.radians(lat))), 1),
                             round((p["lat"] - lat) * 111320, 1)) for p in ring if p]})
    found.sort(key=lambda b: -(b["height_m"] or 0))
    return {"place": name, "lat": lat, "lon": lon, "radius": radius, "buildings": found}


def city_page(city: dict) -> str:
    """A self-contained 3D page of the buildings."""
    page = Path(__file__).with_name("city.html").read_text("utf-8")
    return page.replace("__DATA__", json.dumps(city).replace("<", "\\u003c"))


def city_text(city: dict, count: int = 10) -> str:
    known = [b for b in city["buildings"] if b["height_m"]]
    lines = [city["place"], f"{len(city['buildings'])} buildings within {city['radius']:g} m, "
             f"height known for {len(known)}"]
    lines += [f"{b['height_m']:7.1f} m  {b['name'] or '(no name)'}  [{b['height_source']}]"
              for b in known[:count]]
    return "\n".join([*lines, ATTRIBUTION])


def read_table(file) -> dict:
    """Read a CSV file into {column: values}; number columns become arrays."""
    with open(file, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r]
    if len(rows) < 2:
        raise ValueError("the file has no data rows")
    table = {}
    for i, name in enumerate(rows[0]):
        values = [r[i].strip() if i < len(r) else "" for r in rows[1:]]
        try:
            table[name.strip()] = np.array([float(v) if v else np.nan for v in values])
        except ValueError:
            table[name.strip()] = values
    return table


def dataset(source: str) -> dict:
    """Load CSV data from a file, an https address or Kaggle ("owner/dataset").

    A Kaggle set with one CSV gives its columns; with several, {file name: columns}.
    Kaggle needs: pip install kagglehub, and your own API token (KAGGLE_API_TOKEN).
    """
    if source.startswith("https://"):
        target = history_path().parent / "data" / (
            hashlib.sha256(source.encode()).hexdigest()[:16] + ".csv")
        if not target.exists():
            request = urllib.request.Request(source, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read(200_000_001)
            if len(data) > 200_000_000:
                raise ValueError("the file is larger than 200 MB; download it yourself")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return read_table(target)
    if Path(source).is_file():
        return read_table(source)
    if not re.fullmatch(r"[\w-]+/[\w.-]+", source):
        raise ValueError("give a CSV file, an https address or a Kaggle name like owner/dataset")
    try:
        import kagglehub
    except ImportError:
        raise RuntimeError("Kaggle data needs: pip install kagglehub") from None
    files = sorted(Path(kagglehub.dataset_download(source)).rglob("*.csv"))
    if not files:
        raise ValueError(f"{source} has no CSV files")
    return read_table(files[0]) if len(files) == 1 else {f.name: read_table(f) for f in files}
