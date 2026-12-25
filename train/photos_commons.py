#!/usr/bin/env python3
"""List and fetch forklift photos from Wikimedia Commons whose license is public domain, CC0 or CC BY.     photos_commons.py <folder>
Share-alike files are left out: whether it reaches a trained model is not settled. Writes list.csv with page, author and license of each file."""
import csv, html, json, re, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
API, HEAD = "https://commons.wikimedia.org/w/api.php?", {"User-Agent": "forklift-photo-list/1.0"}
ROOTS = ["Forklifts", "Unidentified forklifts", "Electric forklifts", "Forklifts loading trucks", "Forklifts loading railway wagons", "Liquefied petroleum gas forklifts", "Military forklifts", "Reach trucks", "Rotating forklifts",
         "Forklifts by brand", "Forklifts by country", "Interiors of warehouses", "Warehouse interiors", "Pallet racks", "Pallet racking"]
SKIP = re.compile(r"lego|sign|tire|wheel|bars|manufactur|container handl|toplift|video|model|logo|snowplow|museum|kolodko", re.I)

ROUGH = re.compile(r"militar|army|navy|marine|air force|airm[ae]n|terrain|10K|tractor|railway|truck-mounted|moffett|sideload|rotating|magni", re.I)   # outdoor machines that look nothing like a warehouse truck


def ask(url, wait=1.0):
    """One request at a time with a pause, and as long a pause as the server asks for."""
    for k in range(8):
        time.sleep(wait)
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=60).read()
        except urllib.error.HTTPError as e:
            err = e; time.sleep(int(e.headers.get("Retry-After") or 0) or 10 * (k + 1))
        except OSError as e: err = e; time.sleep(5 * (k + 1))
    raise err


def get(**q):
    return json.loads(ask(API + urllib.parse.urlencode(dict(q, format="json"))))


def pages(**q):
    more = {}
    while True:
        r = get(**q, **more); yield r
        if "continue" not in r: return
        more = r["continue"]


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); seen, todo, rows = set(), [(r, 0) for r in ROOTS], {}
    if (out / "list.csv").exists():                                           # listed before: only fetch
        rows, todo = {r["title"]: r for r in csv.DictReader((out / "list.csv").open())}, []
    while todo:
        cat, depth = todo.pop()
        if cat in seen: continue
        seen.add(cat)
        for r in pages(action="query", list="categorymembers", cmtype="subcat", cmlimit=500, cmtitle="Category:" + cat):
            for m in r.get("query", {}).get("categorymembers", []):
                n = m["title"][9:]
                if depth < 3 and not SKIP.search(n) and re.search(r"forklift|fork lift|stapler|reach truck|sideloader", n, re.I): todo.append((n, depth + 1))
        for r in pages(action="query", generator="categorymembers", gcmtitle="Category:" + cat, gcmtype="file", gcmlimit=100, prop="imageinfo", iiprop="url|extmetadata|mime|size", iiurlwidth=1280):
            for p in r.get("query", {}).get("pages", {}).values():
                i = p.get("imageinfo", [{}])[0]; e = i.get("extmetadata", {}); lic = e.get("LicenseShortName", {}).get("value", "")
                ok = re.match(r"(CC0|CC BY \d|Public domain|PD)", lic) and i.get("mime") == "image/jpeg" and i.get("width", 0) >= 640
                if ok: rows[p["title"]] = dict(file=f"commons_{p['pageid']}.jpg", title=p["title"][5:], page=i["descriptionurl"], license=lic, license_url=e.get("LicenseUrl", {}).get("value", ""),
                                               author=re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", e.get("Artist", {}).get("value", "")))).strip()[:120], category=cat, url=i.get("thumburl") or i["url"])
        print(cat, len(rows), flush=True)
    with (out / "list.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(next(iter(rows.values())))); w.writeheader(); w.writerows(rows.values())

    n, todo = 0, [r for r in rows.values() if not ROUGH.search(r["category"] + r["title"])]
    for r in todo:
        f = out / r["file"]
        try: n += f.exists() or bool(f.write_bytes(ask(r["url"], 2.5)))
        except Exception as e: print("not fetched", r["file"], e, flush=True)
    print("fetched", n, "of", len(todo), "wanted,", len(rows), "listed")


if __name__ == "__main__":
    main()
