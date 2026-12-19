#!/usr/bin/env python3
"""Build the data behind lance.org/community/contributors/.

Reads the full git history of lance-format/lance and of every subproject and
incubating subproject listed on the governance page (cloned into
docs/.cache/repos/), and writes one JSON file with a card for everyone who has
landed a change in any of them, and for every maintainer and PMC member: numbered in the order they first
showed up, titled by the part of Lance they work on most, and tagged with their
governance tier (Contributor, Maintainer or PMC) from the rosters in
`docs/src/community/`.

    # from docs/, with a full (not shallow) clone; blobs are not needed
    uv run python scripts/contributor_cards.py
    uv run python scripts/contributor_cards.py --repo /path/to/lance --out /tmp/c.json

Identity: commits are tied to GitHub accounts by, in order, the roster
(`pmc.yaml`, `maintainers.md`), GitHub noreply addresses, and, when
GITHUB_TOKEN is set, GitHub's REST API (one lookup per unresolved email,
cached in `docs/.cache/contributor-logins.json`). Without a token the build
still works; people it cannot tie to an account get a card without a handle.

Only stdlib + PyYAML (already a dependency of MkDocs).
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.request

import yaml

DOCS = pathlib.Path(__file__).resolve().parent.parent
COMMUNITY = DOCS / "src" / "community"
OWNER, REPO = "lance-format", "lance"

# People asked to be left out (GitHub logins, or the card id for someone
# without an account). Everyone else keeps their number.
EXCLUDE: set[str] = set()

BOTS = re.compile(
    r"(\[bot\]|^dependabot|^github-actions|^renovate|^copilot|^claude$|^devin-ai|^trae cli$"
    r"|^cursor( ?agent)?$|^ai assistant|\(claude\)|^codex|^lance release|^lancedb robot|^devin|^openhands)",
    re.I,
)
BOT_EMAIL = re.compile(r"(\[bot\]|bot@|dev\+gha@lance\.org|lance-dev@|noreply@anthropic|noreply@github\.com$)", re.I)
RELEASE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
NOREPLY = re.compile(r"^(?:\d+\+)?([A-Za-z0-9-]+)@users\.noreply\.github\.com$", re.I)
COAUTHOR = re.compile(r"^Co-authored-by:\s*(.+?)\s*<([^>]+)>", re.I | re.M)
CONVENTIONAL = re.compile(r"^(\w+)(?:\(([^)]*)\))?!?:\s*(.+)")
PR = re.compile(r"\(#(\d+)\)\s*$")

# The parts of Lance a change lands in, in display order, and the title each
# gives its regulars. Lance's mascot is a knight, so the titles lean that way.
AREAS = [
    ("format", "Format & tables", "Format Smith"),
    ("index", "Indexes & search", "Index Ranger"),
    ("encoding", "Encodings", "Encoding Alchemist"),
    ("query", "Query engine", "Query Tactician"),
    ("io", "Storage & namespaces", "Storage Scout"),
    ("bindings", "Python, Java & C++", "Polyglot Herald"),
    ("integrations", "Integrations", "Envoy"),
    ("docs", "Docs", "Chronicler"),
    ("infra", "Build & tooling", "Armorer"),
]
POLYMATH = "Knight of the Round Table"
# Roster members (maintainers, PMC) who have no commits: governance counts
# work outside the codebase, and their roster handles still link to a card.
BANNER = "Banner Bearer"
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
ENGINE = ("format", "index", "encoding", "query", "io")
PRIORITY = {**{a: 3 for a in ENGINE}, "bindings": 2, "docs": 1, "infra": 0}

# path prefix -> (area, place shown as a summit on the card)
PATH_RULES = [
    (r"^rust/lance/src/index", "index", "index"),
    (r"^rust/lance/src/dataset/scanner", "query", "scanner"),
    (r"^rust/lance/src/io", "io", "io"),
    (r"^rust/lance/src/dataset/mem_wal", "format", "mem_wal"),
    (r"^rust/lance/src/dataset/(\w+)", "format", None),
    (r"^rust/lance/src/(\w+)", "format", None),
    (r"^rust/lance-index", "index", "index"),
    (r"^rust/lance-linalg", "index", "linalg"),
    (r"^rust/lance-tokenizer", "index", "fts"),
    (r"^rust/lance-select", "query", "select"),
    (r"^rust/lance-datafusion", "query", "datafusion"),
    (r"^rust/lance-encoding", "encoding", "encoding"),
    (r"^rust/compression", "encoding", "compression"),
    (r"^rust/lance-arrow", "encoding", "arrow"),
    (r"^rust/lance-jsonb", "encoding", "jsonb"),
    (r"^rust/lance-geo", "encoding", "geo"),
    (r"^rust/lance-io", "io", "io"),
    (r"^rust/lance-namespace", "io", "namespace"),
    (r"^rust/lance-file", "format", "file"),
    (r"^rust/lance-table", "format", "table"),
    (r"^rust/lance-core", "format", "core"),
    (r"^protos", "format", "format"),
    (r"^python", "bindings", "python"),
    (r"^rust/pylance", "bindings", "python"),
    (r"^java", "bindings", "java"),
    (r"^cpp", "bindings", "cpp"),
    (r"^(docs|notebooks)/|\.md$", "docs", "docs"),
    (r"^(\.github|ci|benchmarks|test_data|rust/benches|rust/lance-datagen|rust/lance-testing|rust/lance-tools)", "infra", "ci"),
    (r"(Cargo\.(toml|lock)|\.bumpversion|deny\.toml|\.gitignore|Makefile|pyproject\.toml)$", "infra", None),
    (r"^rust/lance/", "format", "dataset"),
]
PATH_RULES = [(re.compile(p), a, pl) for p, a, pl in PATH_RULES]
GENERIC_SCOPE = re.compile(r"^(ci|deps|deps-dev|release|dev|test|tests|docs?|chore|build|rust|lance|all|misc|bench|benches|\*)$")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "anon"


def free_id(base, taken):
    """`base`, or `base-2`, `base-3`, … if taken; the result is then taken too."""
    cid, n = base, 2
    while cid in taken:
        cid, n = f"{base}-{n}", n + 1
    taken.add(cid)
    return cid


def name_keys(name):
    """Ways a name can be written in commits: "Yang Jie", "YangJie", "Jie Yang"."""
    parts = re.findall(r"[a-z0-9]+", name.lower())
    keys = {"".join(parts)}
    if len(parts) == 2:
        keys.add(parts[1] + parts[0])
    return keys


# ---------------------------------------------------------------- rosters
def rosters():
    tiers, info = {}, {}
    for m in yaml.safe_load((COMMUNITY / "pmc.yaml").read_text())["members"]:
        h = m["handle"].lower()
        tiers[h] = "pmc"
        info[h] = {"name": m["name"], "affiliation": m.get("affiliation") or "",
                   "roles": MD_LINK.sub(r"\1", m.get("ecosystem_roles") or "").strip()}
    md = (COMMUNITY / "maintainers.md").read_text()
    table = md.split("## Roster", 1)[1].split("\n## ", 1)[0]
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[0] in ("Name", "") or set(cells[0]) <= {"-"}:
            continue
        h = cells[1].lower()
        tiers.setdefault(h, "maintainer")
        roles = MD_LINK.sub(r"\1", cells[4]).strip() if len(cells) > 4 else ""
        info.setdefault(h, {"name": cells[0], "affiliation": cells[2], "roles": roles})
    return tiers, info


# When each person joined a roster, read from the history of the roster files:
# the first commit whose copy of the file names their handle.
ROSTER_FILES = {
    "docs/src/community/maintainers.md": "maintainer",
    "docs/src/community/pmc.md": "pmc",
    "docs/src/community/pmc.yaml": "pmc",
}
# company logos used without a cards.yaml entry, by roster affiliation
DEFAULT_LOGOS = {"LanceDB": "cards/lancedb.svg"}
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def roster_dates(repo, handles):
    """{(handle, tier): ("NOV 2026", founding?, "2026-11-09")} for everyone on a roster today."""
    log = git(repo, "log", "--reverse", "--format=%H %ad", "--date=short", "--", *ROSTER_FILES)
    found, first = {}, None
    for line in log.splitlines():
        sha, date = line.split()
        for path, tier in ROSTER_FILES.items():
            try:
                text = git(repo, "show", f"{sha}:{path}").lower()
            except subprocess.CalledProcessError:
                continue  # the file didn't exist yet in this commit
            for h in handles:
                if (h, tier) not in found and re.search(rf"(?<![\w-]){re.escape(h)}(?![\w-])", text):
                    first = first or sha
                    y, m, _ = date.split("-")
                    found[(h, tier)] = (f"{MONTHS[int(m) - 1]} {y}", sha == first, date)
    return found


# ---------------------------------------------------------------- releases
def releases(repo):
    rows = []
    for line in git(repo, "for-each-ref", "--format=%(refname:short)|%(creatordate:short)", "refs/tags").splitlines():
        tag, date = line.split("|")
        m = RELEASE.match(tag)
        if m:
            rows.append((tuple(map(int, m.groups())), tag, date))
    rows.sort()
    owner = {}
    seen = []
    for _, tag, _ in rows:
        for sha in git(repo, "rev-list", tag, *[f"^{t}" for t in seen[-40:]]).split():
            owner.setdefault(sha, tag)
        seen.append(tag)
    return [{"tag": t, "date": d} for _, t, d in rows], owner


# ---------------------------------------------------------------- commits
def commits(repo, repo_name=REPO, slug_=f"{OWNER}/{REPO}"):
    # Exact renames use object IDs. Similarity checks would fetch historical blobs in filtered clones.
    raw = git(
        repo,
        "log",
        "HEAD",
        "--no-merges",
        "--find-renames=100%",
        "--format=%x1e%H%x1f%an%x1f%ae%x1f%aI%x1f%s%x1f%b%x1d",
        "--name-only",
    )
    out = []
    for rec in raw.split("\x1e")[1:]:
        head, _, files = rec.partition("\x1d")
        sha, name, email, date, subject, body = head.split("\x1f")
        authors = [(name.strip(), email.strip().lower())]
        authors += [(n.strip(), e.strip().lower()) for n, e in COAUTHOR.findall(body)]
        out.append({
            "repo": repo_name, "slug": slug_,
            "sha": sha, "date": date, "subject": subject.strip(),
            "authors": authors, "files": [f for f in files.split("\n") if f.strip()],
        })
    out.reverse()  # oldest first
    return out


# ---------------------------------------------------------------- subprojects
# The subprojects and incubating subprojects listed on the governance page
# (community/index.md) count too. Their changes land in one part of Lance,
# by repository, unless they only touch docs or CI.
SUBPROJECT_AREAS = {
    "lance-c": "bindings", "lance-go": "bindings",
    "lance-namespace": "io", "lance-namespace-impls": "io",
    "lance-python-doc": "docs", "lance-graph": "query",
}  # everything else: "integrations" (Spark, Ray, DuckDB, Trino, Flink, ...)
REPO_URL = re.compile(r"https://github\.com/([\w.-]+)/([\w.-]+)")


def subprojects():
    """[(name, "owner/repo")] from the Subprojects and Incubating Subprojects tables."""
    text = (COMMUNITY / "index.md").read_text()
    out, section = [], None
    for line in text.splitlines():
        if line.startswith("### "):
            section = line[4:].strip()
        elif section in ("Subprojects", "Incubating Subprojects") and line.startswith("|"):
            m = REPO_URL.search(line)
            if m:
                out.append((m.group(2), f"{m.group(1)}/{m.group(2)}"))
    return out


def fetch_subprojects(cache):
    """Bare, blob-less clones of every subproject, kept up to date in `cache`."""
    found = []
    for name, slug_ in subprojects():
        path = cache / f"{name}.git"
        try:
            # --git-dir, not -C: a broken copy must fail here, not let git find the
            # checkout around the cache and fetch every branch into it
            usable = path.exists() and subprocess.run(
                ["git", "--git-dir", str(path), "rev-parse", "--is-bare-repository"],
                capture_output=True, text=True).stdout.strip() == "true"
            if usable:
                subprocess.run(["git", "--git-dir", str(path), "fetch", "-q", "--filter=blob:none", "origin",
                                "+refs/heads/*:refs/heads/*"], check=True, capture_output=True, text=True)
            else:
                shutil.rmtree(path, ignore_errors=True)
                cache.mkdir(parents=True, exist_ok=True)
                subprocess.run(["git", "clone", "-q", "--bare", "--filter=blob:none",
                                f"https://github.com/{slug_}", str(path)], check=True, capture_output=True)
            found.append((name, slug_, path))
        except subprocess.CalledProcessError as exc:
            print(f"  skipping {slug_}: {exc.stderr.strip()[:200] if exc.stderr else exc}", file=sys.stderr)
    return found


def classify_sub(c):
    files = c["files"]
    if files and all(re.search(r"^(docs?|notebooks)/|\.md$", f) for f in files):
        area = "docs"
    elif files and all(re.search(r"^(\.github|ci)/|(Cargo\.lock|pom\.xml|\.gitignore)$", f) for f in files):
        area = "infra"
    else:
        area = SUBPROJECT_AREAS.get(c["repo"], "integrations")
    return area, c["repo"].removeprefix("lance-")


def classify(c):
    """(area, place) for one commit, from its conventional-commit scope and the files it touches."""
    if c["repo"] != REPO:
        return classify_sub(c)
    votes, places = collections.Counter(), collections.Counter()
    for f in c["files"]:
        for rx, area, place in PATH_RULES:
            m = rx.search(f)
            if m:
                votes[area] += 1
                p = place or (m.group(1) if m.groups() and m.group(1) else None)
                if p:
                    places[(area, p)] += 1
                break
    m = CONVENTIONAL.match(c["subject"])
    kind, scope = (m.group(1).lower(), (m.group(2) or "").lower()) if m else ("", "")
    if kind == "docs":
        votes["docs"] += 1000
    if kind in ("ci", "build") or scope in ("deps", "deps-dev", "ci"):
        votes["infra"] += 1000
    place = None
    scope = scope.split(",")[0].strip().split("/")[-1]
    if scope and not GENERIC_SCOPE.match(scope):
        place = scope.replace("-", "_")
    if not place and places:
        ranked = sorted(places.items(), key=lambda kv: (-PRIORITY[kv[0][0]], -kv[1]))
        place = ranked[0][0][1]
    area = "format"
    for tier in (ENGINE, ("bindings",), ("docs",), ("infra",)):
        tv = {a: n for a, n in votes.items() if a in tier}
        if tv:
            area = max(tv, key=tv.get)
            break
    return area, place


# ---------------------------------------------------------------- identities
class People:
    """Groups emails into people: by roster handle, noreply login, then shared name."""

    def __init__(self, tiers, info, cached):
        self.by_email, self.people = {}, []
        self.name_index = {}
        self.login_index = {}
        self.cached = cached  # email -> login from the GitHub API
        self.roster_names = {}
        for h, v in info.items():
            for key in name_keys(v["name"]):
                self.roster_names.setdefault(key, h)
        self.tiers, self.info = tiers, info

    def login_for(self, name, email):
        if email in self.cached:
            return self.cached[email]
        m = NOREPLY.match(email)
        if m:
            return m.group(1).lower()
        for key in name_keys(name):
            if key in self.roster_names:
                return self.roster_names[key]
        for guess in (name.lower(), email.split("@")[0]):  # a roster handle as name or email
            if guess in self.tiers:
                return guess
        return None

    def get(self, name, email):
        if email in self.by_email:
            return self.by_email[email]
        login = self.login_for(name, email)
        key = min(name_keys(name))
        p = None
        if login and login in self.login_index:
            p = self.login_index[login]
        elif key in self.name_index and (not login or not self.name_index[key]["login"]):
            p = self.name_index[key]
        if p is None:
            p = {"login": None, "names": collections.Counter(), "emails": set(), "commits": []}
            self.people.append(p)
        if login and not p["login"]:
            p["login"] = login
            self.login_index[login] = p
        p["names"][name] += 1
        p["emails"].add(email)
        self.by_email[email] = p
        self.name_index.setdefault(key, p)
        return p

    def merge_handles(self):
        """Folds a person with no login into the person whose login is their
        commit name. Someone who commits as "yuqi1129" from an email GitHub
        can't tie to an account is still yuqi1129; left apart, both cards
        would get the ID "yuqi1129"."""
        for p in [p for p in self.people if not p["login"]]:
            target = next((self.login_index[n.lower()] for n in p["names"] if n.lower() in self.login_index), None)
            if target is None:
                continue
            target["names"].update(p["names"])
            target["emails"] |= p["emails"]
            # a commit can list both emails, so keep each commit once
            commits = {c["sha"]: c for c in target["commits"] + p["commits"]}
            target["commits"] = sorted(commits.values(), key=lambda c: c["date"])
            for email in p["emails"]:
                self.by_email[email] = target
            self.people.remove(p)


def api_logins(history, cache_file):
    """email -> GitHub login via REST, for emails without a noreply address. Needs GITHUB_TOKEN."""
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return {email: login for email, login in cache.items() if login}
    todo = {}
    for c in history:
        n, e = c["authors"][0]
        if e not in cache and not NOREPLY.match(e) and not BOTS.search(n) and not BOT_EMAIL.search(e):
            todo.setdefault(e, (c["slug"], c["sha"]))
    for i, (email, (slug_, sha)) in enumerate(todo.items()):
        req = urllib.request.Request(
            f"https://api.github.com/repos/{slug_}/commits/{sha}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "lance-contributor-cards"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                author = json.load(r).get("author") or {}
            cache[email] = (author.get("login") or "").lower() or None
        except Exception as exc:  # keep going; the email just stays unresolved this run
            print(f"  lookup failed for a commit ({exc})", file=sys.stderr)
        if i % 50 == 0:
            print(f"  resolved {i}/{len(todo)} emails", file=sys.stderr)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache, indent=0, sort_keys=True))
    return {email: login for email, login in cache.items() if login}


# ---------------------------------------------------------------- build
def fetch_avatars(cards, folder):
    """Download each person's GitHub profile picture next to the page, so the
    cards load them from lance.org (no third-party requests, and Save image
    works). Already-downloaded pictures are kept; a failed one leaves initials."""
    folder.mkdir(parents=True, exist_ok=True)
    got = failed = 0
    for c in cards:
        if not c["login"]:
            continue
        path = folder / f"{c['login']}.png"
        if not path.exists():
            req = urllib.request.Request(
                f"https://avatars.githubusercontent.com/{c['login']}?s=240",
                headers={"User-Agent": "lance-contributor-cards"},
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    path.write_bytes(r.read())
                got += 1
            except Exception:
                failed += 1
                continue
        c["avatar"] = f"avatars/{c['login']}.png"
    print(f"avatars: {got} downloaded, {failed} failed", file=sys.stderr)


def change(c):
    ch = {"s": c["subject"][:140], "d": c["date"][:10], "h": c["sha"][:10], "pr": c["pr"], "r": c["release"]}
    if c["repo"] != REPO:
        ch["g"] = c["repo"]   # which subproject; links go to its repository
    return ch


def months(commits):
    """{"2025-10": {"docs": 3, ...}, ...}: their changes by month and area, for
    the contribution wall in the card view."""
    out = {}
    for c in commits:
        by_area = out.setdefault(c["date"][:7], {})
        by_area[c["area"]] = by_area.get(c["area"], 0) + 1
    return out


def roster_cards(tiers, info, joined, extras, carded):
    """Cards for maintainers and PMC members with no commits, so every roster
    handle links to a card. They are numbered by when they joined the roster."""
    cards = []
    for h, tier in tiers.items():
        if h in carded or h in EXCLUDE:
            continue
        extra = extras.get(h, {})
        dates = [joined[k] for k in ((h, "maintainer"), (h, "pmc")) if k in joined]
        cards.append({
            "id": h, "login": h,
            "name": extra.get("name") or info[h]["name"],
            "tier": tier,
            "affiliation": extra.get("company") or info[h]["affiliation"],
            "chibi": extra.get("chibi", ""),
            "logo": extra.get("logo") or DEFAULT_LOGOS.get(info[h]["affiliation"], ""),
            "collectible": extra.get("card", ""),
            "maintainerDate": extra.get("maintainer") or joined.get((h, "maintainer"), ("",))[0],
            "pmcDate": extra.get("pmc") or joined.get((h, "pmc"), ("",))[0],
            "founding": extra.get("founding", bool(joined.get((h, tier), ("", False))[1])),
            "roles": extra.get("roles") or info[h]["roles"],
            "title": BANNER,
            "since": "",
            "first": min(d[2] for d in dates) if dates else dt.date.today().isoformat(),
            "commits": 0, "releases": [], "areas": {}, "months": {}, "places": [],
            "firstChange": None, "changes": [],
        })
    return cards


def build(repo, out, fetch=True, subs=True):
    tiers, info = rosters()
    joined = roster_dates(repo, list(tiers))
    rel, owner = releases(repo)
    rel_index = {r["tag"]: i for i, r in enumerate(rel)}
    history = commits(repo)
    repos = {REPO: f"https://github.com/{OWNER}/{REPO}"}
    if subs:
        for name, slug_, path in fetch_subprojects(DOCS / ".cache" / "repos"):
            history += commits(path, name, slug_)
            repos[name] = f"https://github.com/{slug_}"
    history.sort(key=lambda c: c["date"])   # oldest first, across every repository
    extras_file = COMMUNITY / "cards.yaml"
    extras = {k.lower(): v or {} for k, v in (yaml.safe_load(extras_file.read_text()) or {}).items()} if extras_file.exists() else {}
    logins = api_logins(history, DOCS / ".cache" / "contributor-logins.json")
    # emails GitHub can't tie to an account, such as a work address that shows
    # up as Co-authored-by on someone's own squash-merged PRs
    logins.update({e.lower(): login for login, extra in extras.items() for e in extra.get("emails", [])})
    people = People(tiers, info, logins)

    for c in history:
        c["area"], c["place"] = classify(c)
        c["release"] = owner.get(c["sha"])
        pr = PR.search(c["subject"])
        c["pr"] = int(pr.group(1)) if pr else None
        seen = set()
        for name, email in c["authors"]:
            if BOTS.search(name) or BOT_EMAIL.search(email):
                continue
            p = people.get(name, email)
            if id(p) not in seen:
                seen.add(id(p))
                p["commits"].append(c)

    people.merge_handles()

    # Card IDs are the ?c= link, so they must be unique. Logins and roster
    # handles keep theirs; a person known only by name takes a free slug.
    taken = {p["login"] for p in people.people if p["login"]} | set(tiers)
    cards = []
    for p in people.people:
        if not p["commits"]:
            continue
        login = p["login"]
        name = info.get(login, {}).get("name") if login else None
        if not name:
            # prefer a name with a space ("Will Jones") over a bare handle
            names = sorted(p["names"].items(), key=lambda kv: (" " in kv[0], kv[1]), reverse=True)
            name = names[0][0]
        cid = login or slug(name)
        if cid in EXCLUDE:
            continue
        if not login:
            cid = free_id(cid, taken)
        cs = p["commits"]
        areas = collections.Counter(c["area"] for c in cs)
        places = collections.Counter(c["place"] for c in cs if c["place"])
        total = sum(areas.values())
        top_area, top_n = areas.most_common(1)[0]
        spread = [a for a, n in areas.items() if n / total >= 0.12]
        if total >= 12 and len(spread) >= 4 and top_n / total < 0.4:
            title = POLYMATH
        else:
            title = next(r for k, _, r in AREAS if k == top_area)
        rels = sorted({rel_index[c["release"]] for c in cs if c["release"] in rel_index})
        first = cs[0]
        since = rel[rels[0]]["tag"] if rels else "main"
        extra = extras.get(login or "", {})
        if extra.get("name"):
            name = extra["name"]
        cards.append({
            "id": cid,
            "login": login,
            "name": name,
            "tier": tiers.get(login, "contributor") if login else "contributor",
            "affiliation": extra.get("company") or (info.get(login, {}).get("affiliation", "") if login else ""),
            "chibi": extra.get("chibi", ""),
            "logo": extra.get("logo") or (DEFAULT_LOGOS.get(info.get(login, {}).get("affiliation", "")) if login else "") or "",
            "collectible": extra.get("card", ""),
            "maintainerDate": extra.get("maintainer") or joined.get((login, "maintainer"), ("",))[0],
            "pmcDate": extra.get("pmc") or joined.get((login, "pmc"), ("",))[0],
            # on the roster since governance began (Nov 2025), not added later
            # cards.yaml can set `founding: false` to show the join date instead
            "founding": extra.get("founding", bool(joined.get((login, tiers.get(login, "")), ("", False))[1]) if login else False),
            "roles": extra.get("roles") or (info.get(login, {}).get("roles", "") if login else ""),
            "title": title,
            "since": since,
            "first": first["date"][:10],
            "commits": len(cs),
            "releases": rels,
            "areas": {k: areas[k] for k, _, _ in AREAS if areas[k]},
            "months": months(cs),
            "places": places.most_common(3),
            "firstChange": change(first),
            "changes": [change(c) for c in reversed(cs[-60:])],
        })

    cards += roster_cards(tiers, info, joined, extras, {c["login"] for c in cards if c["login"]})

    if fetch:
        fetch_avatars(cards, COMMUNITY / "avatars")
    cards.sort(key=lambda c: c["first"])
    for i, c in enumerate(cards, 1):
        c["no"] = i
    data = {
        "generated": dt.date.today().isoformat(),
        "repo": f"https://github.com/{OWNER}/{REPO}",
        "repos": repos,
        "areas": [{"key": key, "label": label, "title": title} for key, label, title in AREAS] + [{"key": "*", "label": "Many areas", "title": POLYMATH}],
        "releases": rel,
        "totals": {
            "contributors": len(cards),
            "commits": len(history),
            "releases": len(rel),
            "repos": len(repos),
            "maintainers": sum(c["tier"] == "maintainer" for c in cards),
            "pmc": sum(c["tier"] == "pmc" for c in cards),
        },
        "cards": cards,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    resolved = sum(1 for c in cards if c["login"])
    print(f"{len(cards)} cards ({resolved} tied to GitHub accounts), {len(history)} commits in {len(repos)} repositories, {len(rel)} releases -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=str(DOCS.parent), help="a full clone of lance-format/lance (default: this checkout)")
    ap.add_argument("--out", default=str(COMMUNITY / "contributors.json"))
    ap.add_argument("--no-avatars", action="store_true", help="don't download GitHub profile pictures")
    ap.add_argument("--no-subprojects", action="store_true", help="count lance-format/lance only")
    a = ap.parse_args()
    if git(a.repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        sys.exit("this clone is shallow; run `git fetch --unshallow --filter=blob:none` first")
    build(pathlib.Path(a.repo), pathlib.Path(a.out), fetch=not a.no_avatars, subs=not a.no_subprojects)


if __name__ == "__main__":
    main()
