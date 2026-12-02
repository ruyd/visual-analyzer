#!/usr/bin/env python3
"""visual-fetch: turn page or media URLs into LOCAL files for visual-analyze (the analyzer itself never fetches).

  visual-fetch <url> ... [--full] [--out DIR] [--json]

Prints one line per URL: the local path to analyse (a file, or a folder of preview frames) or a clear reason why
the URL can't be fetched by a script. Cache: ~/.cache/visual-analyzer/fetch/<source>-<id>/ (re-used).

Default = screening mode (no full downloads):
  Pexels video page   storyboard previews images.pexels.com/videos/<id>/pictures/preview-N.jpeg (387 px, 3 frames);
                      if they 404 (older videos): an 8 s clip cut from the middle of the CDN file with ffmpeg
                      (HTTP range reads, ~1 MB), so motion can still be measured.
  --full              Pexels video: the whole file via www.pexels.com/download/video/<id>/ (curl follows the redirect).
  Pexels photo page   images.pexels.com/photos/<id>/pexels-photo-<id>.jpeg?w=1920
  Unsplash            images.unsplash.com/photo-... links (fetched with w=4000&q=90&fm=jpg). unsplash.com pages return
                      401 to scripts: open the page in a browser and copy the image link.
  Pixabay             cdn.pixabay.com links download. pixabay.com pages are behind Cloudflare: open the page in a
                      browser and copy the cdn.pixabay.com media link.
  Wikimedia Commons   commons.wikimedia.org/wiki/File:X -> Special:FilePath/X (rate-limited: one file per ~90 s).
  Any direct http(s) media URL (.mp4 .mov .webm .jpg .png .webp ...): downloaded as is.
Honest client: urllib / curl / ffmpeg with their own identity plus a 'visual-analyzer' tag. Never spoofs a browser.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, urllib.parse, urllib.request

CACHE = os.path.join(os.path.expanduser(os.environ.get("VISUAL_ANALYZER_CACHE", "~/.cache/visual-analyzer")), "fetch")
UA = "visual-analyzer/1.0 (local footage pre-screen)"
MEDIA = (".mp4", ".mov", ".webm", ".m4v", ".mkv", ".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".tif", ".tiff")
VIDEO = (".mp4", ".mov", ".webm", ".m4v", ".mkv")


class FetchError(Exception):
    pass


def http_get(url, dest, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
    except urllib.error.HTTPError as e:
        raise FetchError(f"HTTP {e.code} for {url}")
    except Exception as e:
        raise FetchError(f"{type(e).__name__} for {url}: {e}")
    os.replace(dest + ".part", dest)
    return dest


def resolve_redirect(url):
    """Final URL after redirects (HEAD via curl, which follows Pexels' download redirect)."""
    r = subprocess.run(["curl", "-sIL", "-o", "/dev/null", "-w", "%{url_effective} %{http_code}", "-A", UA, url],
                       capture_output=True, text=True, timeout=60)
    final, _, code = r.stdout.strip().rpartition(" ")
    if not final or not code.startswith("2"):
        raise FetchError(f"HTTP {code or '?'} resolving {url}")
    return final


def curl_download(url, dest):
    r = subprocess.run(["curl", "-sSL", "--fail", "-A", UA, "-o", dest + ".part", url], capture_output=True, text=True)
    if r.returncode:
        raise FetchError(f"download failed for {url}: {r.stderr.strip()[:200]}")
    os.replace(dest + ".part", dest)
    return dest


def cut_middle(url, dest, secs=8.0):
    """8 s from the middle of a remote video, re-encoded small (ffmpeg reads only the ranges it needs)."""
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", url],
                       capture_output=True, text=True, timeout=120).stdout.strip()
    try:
        dur = float(d)
    except ValueError:
        raise FetchError(f"can't read the video at {url}")
    start = max(0.0, dur / 2 - secs / 2)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{min(secs, dur):.2f}", "-i", url,
                        "-vf", "scale='min(1280,iw)':-2", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                        dest + ".part.mp4"], capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise FetchError(f"ffmpeg cut failed: {r.stderr.strip()[:200]}")
    os.replace(dest + ".part.mp4", dest)
    return dest, dur


def slot(name):
    d = os.path.join(CACHE, re.sub(r"[^\w.-]", "_", name)[:120]); os.makedirs(d, exist_ok=True)
    return d


def write_meta(d, meta):
    json.dump(meta, open(os.path.join(d, "source.json"), "w"), indent=1)
    return meta


def done(d, mode):
    """Cached result for this slot + mode, if any."""
    p = os.path.join(d, "source.json")
    if os.path.exists(p):
        m = json.load(open(p))
        if m.get("mode") == mode and all(os.path.exists(os.path.join(d, f)) for f in m.get("files", [])):
            return m
    return None


def pexels_video(vid, url, full):
    d = slot(f"pexels-{vid}")
    mode = "full" if full else "preview"
    m = done(d, mode) or (done(d, "clip") if not full else None)
    if m:
        return d, m
    page = url if "pexels.com" in url else f"https://www.pexels.com/video/{vid}/"
    if not full:
        got = []
        for i in (2, 7, 12):
            f = f"preview-{i}.jpg"
            try:
                http_get(f"https://images.pexels.com/videos/{vid}/pictures/preview-{i}.jpeg", os.path.join(d, f))
                got.append(f)
            except FetchError:
                pass
        if got:
            return d, write_meta(d, {"url": url, "page": page, "source": "pexels", "id": vid, "mode": "preview",
                                     "kind": "frames", "files": got, "note": "387 px storyboard previews"})
        cdn = resolve_redirect(f"https://www.pexels.com/download/video/{vid}/")
        _, dur = cut_middle(cdn, os.path.join(d, "clip.mp4"))
        return d, write_meta(d, {"url": url, "page": page, "source": "pexels", "id": vid, "mode": "clip",
                                 "kind": "video", "files": ["clip.mp4"], "media": cdn, "full_duration": dur,
                                 "clip_start": round(max(0.0, dur / 2 - 4.0), 2),
                                 "note": "no storyboard previews: 8 s cut from the middle of the CDN file"})
    cdn = resolve_redirect(f"https://www.pexels.com/download/video/{vid}/")
    curl_download(cdn, os.path.join(d, "full.mp4"))
    return d, write_meta(d, {"url": url, "page": page, "source": "pexels", "id": vid, "mode": "full",
                             "kind": "video", "files": ["full.mp4"], "media": cdn})


def single(name, url, media_url, source, ext=None, **extra):
    d = slot(name)
    m = done(d, "full")
    if m:
        return d, m
    ext = ext or os.path.splitext(urllib.parse.urlparse(media_url).path)[1].lower() or ".jpg"
    f = "media" + ext
    if ext in VIDEO:
        curl_download(media_url, os.path.join(d, f))
    else:
        http_get(media_url, os.path.join(d, f))
    return d, write_meta(d, {"url": url, "source": source, "mode": "full", "kind": "video" if ext in VIDEO else "image",
                             "files": [f], "media": media_url, **extra})


def fetch(url, full=False):
    """URL -> (local dir, meta). Raises FetchError with a human reason."""
    u = urllib.parse.urlparse(url)
    host, path = u.netloc.lower(), u.path
    if host.endswith("pexels.com"):
        m = re.search(r"/(?:videos?)/(?:[^/]*?-)?(\d{4,})", path)
        if m and ("/video" in path or host.startswith("videos.")):
            return pexels_video(m.group(1), url, full)
        m = re.search(r"/photos?/(?:[^/]*?-)?(\d{4,})", path)
        if m:
            pid = m.group(1)
            return single(f"pexels-photo-{pid}", url,
                          f"https://images.pexels.com/photos/{pid}/pexels-photo-{pid}.jpeg?auto=compress&w=1920",
                          "pexels", ext=".jpg", page=url if host == "www.pexels.com" else None)
        if path.lower().endswith(MEDIA):
            return single("direct-" + hashlib.sha1(url.encode()).hexdigest()[:10], url, url, "pexels")
        raise FetchError(f"no Pexels video/photo id in {url}")
    if host == "images.unsplash.com":
        q = dict(urllib.parse.parse_qsl(u.query)); q.update({"w": "4000", "q": "90", "fm": "jpg"})
        media = urllib.parse.urlunparse(u._replace(query=urllib.parse.urlencode(q)))
        return single("unsplash-" + os.path.basename(path)[:60], url, media, "unsplash", ext=".jpg")
    if host.endswith("unsplash.com"):
        raise FetchError("unsplash.com pages return 401 to scripts: open the page in a browser and pass the "
                         "images.unsplash.com/photo-... link instead")
    if host == "cdn.pixabay.com":
        return single("pixabay-" + hashlib.sha1(url.encode()).hexdigest()[:10], url, url, "pixabay")
    if host.endswith("pixabay.com"):
        raise FetchError("pixabay.com pages are behind Cloudflare for scripts: open the page in a browser and pass "
                         "the cdn.pixabay.com/... media link (videos: the _large.mp4) instead")
    if host == "commons.wikimedia.org" and "/wiki/File:" in path:
        name = urllib.parse.unquote(path.split("/wiki/File:", 1)[1])
        media = resolve_redirect("https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(name))
        return single("commons-" + hashlib.sha1(name.encode()).hexdigest()[:10], url, media, "wikimedia",
                      ext=os.path.splitext(name)[1].lower(), page=url)
    if path.lower().endswith(MEDIA):
        return single("direct-" + hashlib.sha1(url.encode()).hexdigest()[:10], url, url, host)
    raise FetchError(f"not a known page or a direct media link: {url} (pass a file URL ending in .mp4/.jpg/...)")


def local_target(d, meta):
    """What to hand the analyzer: the folder (preview frames) or the single media file."""
    return d if meta["kind"] == "frames" else os.path.join(d, meta["files"][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--full", action="store_true", help="download whole videos instead of previews / an 8 s cut")
    ap.add_argument("--out", help="also copy the fetched files into this folder")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    bad = 0
    for url in a.urls:
        try:
            d, meta = fetch(url, a.full)
            target = local_target(d, meta)
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                name = os.path.basename(d)
                for f in meta["files"]:
                    shutil.copy2(os.path.join(d, f), os.path.join(a.out, f"{name}-{f}"))
            print(json.dumps({"url": url, "local": target, **meta}) if a.json else f"{target}\t{meta['mode']}\t{url}")
        except FetchError as e:
            bad += 1
            print(json.dumps({"url": url, "error": str(e)}) if a.json else f"ERROR\t{e}", file=sys.stdout)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
