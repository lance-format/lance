"""MkDocs hook: a page and a link preview image for every contributor card.

Every card gets its own address, `community/contributors/<id>/`: a copy of the
Contributor Roster page (`community/contributors.md`) that opens with that card
showing, and whose Open Graph and Twitter tags describe that person, so link
unfurlers (Slack, X, LinkedIn) can show their card. The pages are added to the
build in `on_files`; they stay out of the nav, and `on_post_build` drops them
from the search index (MkDocs' search has no per-page exclude).

The preview images (`<id>/og.jpg`, 1200 x 630, plus `community/contributors/og.jpg`
for the roster itself) are drawn by the same `contributors.js` in headless
Chromium (Playwright), so they match the site exactly. They are cached in
`docs/.cache/contributor-og/` by a hash of everything the front of the card is
drawn from, so only changed cards are drawn again.

`LANCE_DOCS_CARD_PREVIEWS` picks whether images are drawn:
  unset  on `mkdocs build` / `gh-deploy`, not on `serve`; failures only warn
  1      always, and a failure stops the build (the deploy workflow sets this)
  0      never

Registered via `hooks:` in `mkdocs.yml`. Needs `community/contributors.json`
(`docs/scripts/contributor_cards.py`); without it this hook does nothing.
"""

import asyncio
import base64
import functools
import hashlib
import http.server
import json
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

import yaml
from mkdocs.structure.files import File

log = logging.getLogger("mkdocs.hooks.contributor_pages")

ROSTER = "community/contributors"
ENV = "LANCE_DOCS_CARD_PREVIEWS"
ID = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
TIER = {"pmc": "PMC member", "maintainer": "Maintainer", "contributor": "Contributor"}
MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
# Fields only the back of the card or the card view uses; leaving them out of
# the hash keeps a new commit from redrawing a preview that looks the same.
BACK_ONLY = ("changes", "firstChange")
TABS = 4
IMAGE = "og.jpg"

# Draws previews with the site's own renderer (window.LanceCards). Part of the
# cache key, so changing the layout here redraws every image.
COMPOSE_JS = r"""
(() => {
  const OG_W = 1200, OG_H = 630, INK = "#0E0C14";
  const byId = {};
  window.LanceCards.data().cards.forEach((c) => { byId[c.id] = c; });
  async function front(card) {
    const c = document.createElement("canvas");
    await window.LanceCards.render(c, card, "front", 1200);
    return c;
  }
  function backdrop(ctx) {
    ctx.fillStyle = INK;
    ctx.fillRect(0, 0, OG_W, OG_H);
    const g = ctx.createRadialGradient(OG_W / 2, OG_H / 2, 40, OG_W / 2, OG_H / 2, 640);
    g.addColorStop(0, "rgba(98,94,255,0.28)");
    g.addColorStop(1, "rgba(98,94,255,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, OG_W, OG_H);
  }
  function place(ctx, card, cx, cy, w, angle) {
    const h = w / 1.6;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angle);
    ctx.shadowColor = "rgba(0,0,0,0.6)";
    ctx.shadowBlur = 40;
    ctx.shadowOffsetY = 14;
    ctx.drawImage(card, -w / 2, -h / 2, w, h);
    ctx.restore();
  }
  function canvas() {
    const out = document.createElement("canvas");
    out.width = OG_W;
    out.height = OG_H;
    return out;
  }
  window.__lcCard = async (id) => {
    const out = canvas(), ctx = out.getContext("2d");
    backdrop(ctx);
    place(ctx, await front(byId[id]), OG_W / 2, OG_H / 2, 880, 0);
    return out.toDataURL("image/jpeg", 0.9);
  };
  window.__lcRoster = async (ids, count) => {
    const out = canvas(), ctx = out.getContext("2d");
    backdrop(ctx);
    const faces = await Promise.all(ids.map((id) => front(byId[id])));
    ctx.fillStyle = "#FFFFFF";
    ctx.font = '700 52px "Space Grotesk", sans-serif';
    ctx.textAlign = "center";
    ctx.fillText("Lance Contributor Roster", OG_W / 2, 84);
    ctx.fillStyle = "#B3B1FF";
    ctx.font = '500 22px "Roboto Mono", monospace';
    ctx.fillText(count + " CONTRIBUTORS · A CARD FOR EACH", OG_W / 2, 126);
    // contributor left, maintainer right, PMC in front
    place(ctx, faces[2], 330, 390, 500, -0.12);
    place(ctx, faces[1], 870, 390, 500, 0.12);
    place(ctx, faces[0], OG_W / 2, 380, 560, 0);
    return out.toDataURL("image/jpeg", 0.9);
  };
})();
"""

_command = None


def on_startup(command, dirty):
    global _command
    _command = command


def _month(iso):
    year, mon = iso.split("-")[:2]
    return f"{MONTHS[int(mon) - 1]} {year}"


def describe(card):
    """The og:title and og:description of a card's page."""
    title = f"{card['name']} · Lance contributor No. {card['no']:04d}"
    parts = [TIER[card["tier"]], card["title"]]
    if card.get("affiliation"):
        parts.append(card["affiliation"])
    n = card.get("commits") or 0
    if n:
        parts.append(
            f"{n:,} commit{'s' if n != 1 else ''} since {_month(card['first'])}"
        )
    else:
        parts.append("contributes outside the codebase")
    return title, " · ".join(parts)


def card_page(card, roster_md):
    """Markdown for community/contributors/<id>.md: the roster page, with
    front matter that names this card and describes it for link previews."""
    title, description = describe(card)
    match = re.match(r"^---\n(.*?)\n---\n", roster_md, re.S)
    meta = yaml.safe_load(match.group(1)) if match else {}
    body = roster_md[match.end() :] if match else roster_md
    meta.update(
        {
            "title": title,
            "description": description,
            "lc_card": card["id"],
        }
    )
    # the page sits a folder below the roster, so relative links climb one more
    body = re.sub(r"\]\((?![a-z]+:|#|/)", "](../", body)
    return (
        f"---\n{yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)}---\n{body}"
    )


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    return _sha(path.read_bytes()) if path.is_file() else "missing"


def card_key(card, community_dir, renderer):
    """Changes whenever the front of this card would be drawn differently."""
    front = {k: v for k, v in card.items() if k not in BACK_ONLY}
    front["releases"] = len(card.get("releases") or [])
    files = {
        k: _file_sha(community_dir / card[k])
        for k in ("chibi", "logo", "avatar")
        if card.get(k)
    }
    blob = json.dumps([renderer, front, files], sort_keys=True).encode()
    return _sha(blob)[:16]


def roster_picks(cards):
    """The roster preview's three cards: the lowest-numbered PMC member,
    maintainer and contributor."""
    picks = []
    for tier in ("pmc", "maintainer", "contributor"):
        tiered = [c for c in cards if c["tier"] == tier]
        if not tiered:
            return []
        picks.append(min(tiered, key=lambda c: c["no"])["id"])
    return picks


def _mode():
    value = os.environ.get(ENV, "").strip()
    if value == "0":
        return None
    if value == "1":
        return "require"
    return None if _command == "serve" else "try"


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


async def _draw(url, jobs, tabs):
    from playwright.async_api import async_playwright

    queue, out = list(jobs), {}

    async def worker(browser):
        page = await browser.new_page(
            viewport={"width": 1280, "height": 800}, device_scale_factor=1
        )
        await page.goto(url)
        await page.wait_for_function(
            "() => window.LanceCards && window.LanceCards.data()", timeout=120_000
        )
        await page.evaluate(COMPOSE_JS)
        while queue:
            key, kind, args = queue.pop()
            data_url = await page.evaluate(f"(a) => window.{kind}(...a)", args)
            out[key] = base64.b64decode(data_url.split(",", 1)[1])

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        await asyncio.gather(*(worker(browser) for _ in range(tabs)))
        await browser.close()
    return out


def _render(site_dir, jobs):
    """Draws each (key, kind, args) job in headless Chromium, on a few tabs at
    once; returns {key: jpeg bytes}."""
    handler = functools.partial(_Quiet, directory=str(site_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/{ROSTER}/"
        tabs = max(1, min(TABS, len(jobs)))
        return asyncio.run(_draw(url, jobs, tabs))
    finally:
        server.shutdown()


def _images(site_dir, cache_dir, data):
    """Puts og.jpg in place for the roster and every card, drawing the ones the
    cache doesn't have. Returns how many were drawn."""
    community = site_dir / "community"
    roster = site_dir / ROSTER
    renderer = _sha(
        (site_dir / "assets/contributors.js").read_bytes()
        + (site_dir / "logo/wide.png").read_bytes()
        + COMPOSE_JS.encode()
    )
    cards = [c for c in data["cards"] if ID.match(c["id"])]
    keys = {c["id"]: card_key(c, community, renderer) for c in cards}
    wanted = {
        roster / c["id"] / IMAGE: (keys[c["id"]], "__lcCard", [c["id"]]) for c in cards
    }
    picks = roster_picks(cards)
    if picks:
        count = data["totals"]["contributors"]
        key = _sha(json.dumps([[keys[p] for p in picks], count]).encode())[:16]
        wanted[roster / IMAGE] = (key, "__lcRoster", [picks, count])

    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = {
        job[0]: job
        for job in wanted.values()
        if not (cache_dir / f"{job[0]}.jpg").exists()
    }
    if todo:
        start = time.monotonic()
        for key, image in _render(site_dir, todo.values()).items():
            (cache_dir / f"{key}.jpg").write_bytes(image)
        log.info(
            "Drew %d of %d contributor card previews in %.1fs",
            len(todo),
            len(wanted),
            time.monotonic() - start,
        )
    else:
        log.info("All %d contributor card previews were cached", len(wanted))
    for dest, (key, _, _) in wanted.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache_dir / f"{key}.jpg", dest)
    # drop previews no card uses any more
    used = {f"{job[0]}.jpg" for job in wanted.values()}
    for stale in cache_dir.glob("*"):
        if stale.name not in used:
            stale.unlink()
    return len(todo)


def _cards(config):
    data_path = Path(config["docs_dir"]) / "community/contributors.json"
    if not data_path.is_file():
        return None
    return json.loads(data_path.read_text(encoding="utf-8"))


def on_files(files, config):
    data = _cards(config)
    roster = files.get_file_from_path("community/contributors.md")
    if data is None or roster is None:
        return files
    roster_md = Path(roster.abs_src_path).read_text(encoding="utf-8")
    for card in data["cards"]:
        if not ID.match(card["id"]):
            log.warning(
                "Contributor card id %r can't be a URL path; skipping its page",
                card["id"],
            )
            continue
        files.append(
            File.generated(
                config, f"{ROSTER}/{card['id']}.md", content=card_page(card, roster_md)
            )
        )
    return files


def drop_from_search(index_path):
    """Leaves only the roster itself in the search index, not its copy per card."""
    if not index_path.is_file():
        return
    index = json.loads(index_path.read_text(encoding="utf-8"))
    card_page = re.compile(rf"^{ROSTER}/[^/#]+/")
    index["docs"] = [d for d in index["docs"] if not card_page.match(d["location"])]
    index_path.write_text(json.dumps(index), encoding="utf-8")


def on_post_build(config):
    data = _cards(config)
    site_dir = Path(config["site_dir"])
    if data is not None:
        drop_from_search(site_dir / "search/search_index.json")
    mode = _mode()
    if data is None or mode is None or not (site_dir / ROSTER / "index.html").is_file():
        return
    cache_dir = Path(config["config_file_path"]).parent / ".cache/contributor-og"
    try:
        _images(site_dir, cache_dir, data)
    except Exception as err:
        if mode == "require":
            raise
        log.warning(
            "Skipped contributor card previews (set %s=0 to silence): %s", ENV, err
        )
