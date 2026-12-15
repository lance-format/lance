"""Tests for the contributor cards: the data build, the roster links and the
per-card pages with link previews."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml
from mkdocs.commands.build import build
from mkdocs.config import load_config

DOCS_DIR = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, DOCS_DIR / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cards = _load("contributor_cards", "scripts/contributor_cards.py")
links = _load("contributor_links", "hooks/contributor_links.py")
pages = _load("contributor_pages", "hooks/contributor_pages.py")


def commit(files, subject="fix: something", repo=cards.REPO):
    return {"files": files, "subject": subject, "repo": repo}


class ClassifyTests(unittest.TestCase):
    def test_area_follows_the_crate_not_the_bindings(self):
        area, place = cards.classify(
            commit(["rust/lance-index/src/ivf.rs", "python/python/lance/indices.py"])
        )
        self.assertEqual((area, place), ("index", "index"))

    def test_docs_and_ci_commits(self):
        self.assertEqual(cards.classify(commit(["docs/src/guide.md"], "docs: typo"))[0], "docs")
        self.assertEqual(cards.classify(commit([".github/workflows/ci.yml"], "ci: bump"))[0], "infra")

    def test_scope_names_the_place(self):
        area, place = cards.classify(commit(["rust/lance-index/src/fts.rs"], "feat(fts): faster"))
        self.assertEqual((area, place), ("index", "fts"))

    def test_subprojects_land_by_repository(self):
        self.assertEqual(cards.classify(commit(["src/lib.rs"], repo="lance-spark")), ("integrations", "spark"))
        self.assertEqual(cards.classify(commit(["src/lib.rs"], repo="lance-c")), ("bindings", "c"))
        self.assertEqual(cards.classify(commit(["README.md"], repo="lance-spark"))[0], "docs")


class IdentityTests(unittest.TestCase):
    def test_name_keys_ignore_spacing_and_order(self):
        self.assertTrue(cards.name_keys("Yang Jie") & cards.name_keys("YangJie"))
        self.assertTrue(cards.name_keys("Jie Yang") & cards.name_keys("Yang Jie"))

    def test_people_merge_emails_by_name_and_noreply_login(self):
        people = cards.People({"wjones127": "pmc"}, {"wjones127": {"name": "Will Jones"}}, {})
        a = people.get("Will Jones", "will@example.com")
        b = people.get("Will Jones", "12345+wjones127@users.noreply.github.com")
        self.assertIs(a, b)
        self.assertEqual(a["login"], "wjones127")

    def test_known_emails_merge_a_coauthor_into_one_person(self):
        # a work email in Co-authored-by lines on their own squash-merged PRs
        people = cards.People({}, {}, {"belanhd@outlook.com": "wojiaodoubao", "lijinglun@bytedance.com": "wojiaodoubao"})
        self.assertIs(people.get("Jinglun", "belanhd@outlook.com"), people.get("lijinglun", "lijinglun@bytedance.com"))

    def test_a_commit_name_that_is_a_login_joins_that_person(self):
        people = cards.People({}, {}, {"me@work.example": "yuqi1129"})
        account = people.get("Mini Yu", "me@work.example")
        handle = people.get("yuqi1129", "me@laptop.example")  # an email GitHub can't tie to an account
        shared = {"sha": "b", "date": "2026-02-01"}
        account["commits"] += [{"sha": "a", "date": "2026-01-01"}, shared]
        handle["commits"] += [shared, {"sha": "c", "date": "2026-03-01"}]
        people.merge_handles()
        self.assertEqual(people.people, [account])
        self.assertEqual([c["sha"] for c in account["commits"]], ["a", "b", "c"])
        self.assertIs(people.get("yuqi1129", "me@laptop.example"), account)

    def test_people_known_only_by_name_get_unique_ids(self):
        taken = {"jane-doe"}   # a login
        self.assertEqual([cards.free_id("jane-doe", taken) for _ in range(2)], ["jane-doe-2", "jane-doe-3"])
        self.assertEqual(cards.free_id("john-roe", taken), "john-roe")

    def test_cards_yaml_emails_are_valid(self):
        extras = cards.yaml.safe_load((cards.COMMUNITY / "cards.yaml").read_text())
        for login, extra in extras.items():
            for email in (extra or {}).get("emails", []):
                self.assertIn("@", email, login)

    def test_coding_agents_are_not_people(self):
        self.assertTrue(cards.BOTS.search("TRAE CLI"))


class SubprojectTests(unittest.TestCase):
    def test_reads_both_subproject_tables(self):
        names = [name for name, _ in cards.subprojects()]
        self.assertIn("lance-spark", names)   # Subprojects
        self.assertIn("lance-trino", names)   # Incubating Subprojects
        self.assertNotIn("lance", names)

    def test_a_broken_cached_copy_is_cloned_again(self):
        # The cache sits inside a checkout (docs/.cache/repos). An emptied copy
        # once let git fall back to that checkout and fetch every branch into it.
        real_run = subprocess.run

        def run(args, **kwargs):
            if args[:2] == ["git", "clone"]:   # stand in for GitHub
                return real_run(["git", "init", "-q", "--bare", args[-1]], check=True)
            return real_run(args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp)
            real_run(["git", "init", "-q", str(checkout)], check=True)
            broken = checkout / "cache" / "lance-spark.git"
            (broken / "objects").mkdir(parents=True)   # no HEAD: not a repository
            with mock.patch.object(cards, "subprojects", return_value=[("lance-spark", "lance-format/lance-spark")]), \
                    mock.patch.object(cards.subprocess, "run", side_effect=run) as calls:
                found = cards.fetch_subprojects(checkout / "cache")
            self.assertEqual(found, [("lance-spark", "lance-format/lance-spark", broken)])
            self.assertTrue((broken / "HEAD").is_file())
            self.assertFalse(any("fetch" in c.args[0] for c in calls.call_args_list))


class RosterTests(unittest.TestCase):
    def test_ecosystem_roles_come_from_both_rosters_without_links(self):
        tiers, info = cards.rosters()
        self.assertEqual(tiers["walterddr"], "maintainer")
        self.assertIn("Apache Flink Committer", info["walterddr"]["roles"])   # maintainers.md
        self.assertIn("Apache OpenDAL PMC Chair", info["xuanwo"]["roles"])     # pmc.yaml
        self.assertNotIn("](", info["xuanwo"]["roles"])

    def test_roster_members_without_commits_get_a_card(self):
        tiers = {"carded": "pmc", "newpmc": "pmc", "founder": "maintainer"}
        info = {
            "carded": {"name": "Has Commits", "affiliation": "", "roles": ""},
            "newpmc": {"name": "New Member", "affiliation": "LanceDB", "roles": "Apache Foo PMC Member"},
            "founder": {"name": "Day One", "affiliation": "Acme", "roles": ""},
        }
        joined = {
            ("newpmc", "maintainer"): ("NOV 2025", True, "2025-11-17"),
            ("newpmc", "pmc"): ("NOV 2026", False, "2026-11-09"),
            ("founder", "maintainer"): ("NOV 2025", True, "2025-11-17"),
        }
        extras = {"founder": {"founding": False}}
        made = {c["id"]: c for c in cards.roster_cards(tiers, info, joined, extras, carded={"carded"})}

        self.assertEqual(set(made), {"newpmc", "founder"})
        pmc = made["newpmc"]
        self.assertEqual((pmc["title"], pmc["commits"], pmc["changes"], pmc["months"]), (cards.BANNER, 0, [], {}))
        self.assertEqual(pmc["first"], "2025-11-17")   # numbered by when they joined a roster
        self.assertEqual((pmc["maintainerDate"], pmc["pmcDate"]), ("NOV 2025", "NOV 2026"))
        self.assertFalse(pmc["founding"])              # founding only counts for their current tier
        self.assertEqual(pmc["roles"], "Apache Foo PMC Member")
        self.assertEqual(pmc["logo"], "cards/lancedb.svg")
        self.assertFalse(made["founder"]["founding"])  # cards.yaml opt-out


class StatsTests(unittest.TestCase):
    def test_months_count_changes_by_month_and_area(self):
        history = [
            {"date": "2025-10-03T10:00:00", "area": "docs"},
            {"date": "2025-10-28T10:00:00", "area": "docs"},
            {"date": "2025-10-30T10:00:00", "area": "index"},
            {"date": "2026-01-02T10:00:00", "area": "docs"},
        ]
        self.assertEqual(cards.months(history), {
            "2025-10": {"docs": 2, "index": 1},
            "2026-01": {"docs": 1},
        })
        self.assertEqual(cards.months([]), {})

    def test_card_view_shows_stats_above_the_changes(self):
        template = (DOCS_DIR / "theme/contributors.html").read_text()
        self.assertLess(template.index("data-lc-stats"), template.index('id="changes"'))
        for hook in ('data-lc-stat="commits"', 'data-lc-stat="releases"', "data-lc-wall", "data-lc-rel"):
            self.assertIn(hook, template)


class RosterLinkTests(unittest.TestCase):
    def test_handles_in_the_roster_link_to_cards(self):
        markdown = "\n".join([
            "# PMC",
            "## Roster",
            "| Name | GitHub Handle | Affiliation |",
            "|------|---------------|-------------|",
            "| Will Jones | wjones127 | LanceDB |",
            "",
            "## Becoming a PMC Member",
            "| a | b |",
        ])
        page = SimpleNamespace(file=SimpleNamespace(src_uri="community/pmc.md"))
        out = links.on_page_markdown(markdown, page, {}, None)
        self.assertIn("[wjones127](../contributors/?c=wjones127)", out)
        self.assertIn("?tier=pmc#roster", out)
        self.assertIn("| a | b |", out)   # tables outside the roster are left alone

    def test_other_pages_are_untouched(self):
        page = SimpleNamespace(file=SimpleNamespace(src_uri="community/voting.md"))
        self.assertEqual(links.on_page_markdown("| x | y |", page, {}, None), "| x | y |")


def card(**kw):
    c = {
        "id": "eddyxu", "login": "eddyxu", "name": "Lei Xu", "tier": "pmc", "no": 1,
        "title": "Polyglot Herald", "affiliation": "LanceDB", "first": "2022-07-07",
        "commits": 739, "releases": [0, 1, 2], "areas": {"format": 3},
        "firstChange": {"s": "Initial commit"}, "changes": [{"s": "fix: a"}],
    }
    c.update(kw)
    return c


class CardPageTests(unittest.TestCase):
    def test_description(self):
        self.assertEqual(pages.describe(card()), (
            "Lei Xu · Lance contributor No. 0001",
            "PMC member · Polyglot Herald · LanceDB · 739 commits since Jul 2022"))
        one = card(tier="contributor", affiliation="", commits=1, first="2023-04-02")
        self.assertEqual(pages.describe(one)[1], "Contributor · Polyglot Herald · 1 commit since Apr 2023")
        none = card(tier="maintainer", commits=0, title="Banner Bearer")
        self.assertTrue(pages.describe(none)[1].endswith("contributes outside the codebase"))

    def test_card_page_is_the_roster_with_this_card(self):
        roster = "---\ntemplate: contributors.html\ntitle: Contributor Roster\n---\n" \
            "See [governance](./index.md#contributors), [PMC](pmc.md), [titles](#titles) and [GitHub](https://github.com).\n"
        out = pages.card_page(card(), roster)
        meta = yaml.safe_load(out.split("---\n")[1])
        self.assertEqual(meta["template"], "contributors.html")
        self.assertEqual((meta["lc_card"], meta["title"]), ("eddyxu", "Lei Xu · Lance contributor No. 0001"))
        self.assertTrue(meta["description"].startswith("PMC member"))
        # one folder down from the roster, so relative links climb one more
        self.assertIn("[governance](.././index.md#contributors), [PMC](../pmc.md), [titles](#titles)", out)
        self.assertIn("[GitHub](https://github.com)", out)

    def test_preview_key_follows_the_front_of_the_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            community = Path(tmp)
            (community / "avatars").mkdir()
            (community / "avatars/eddyxu.png").write_bytes(b"one")
            base = card(avatar="avatars/eddyxu.png")
            key = pages.card_key(base, community, "r1")
            # the back of the card and the card view don't change the preview
            self.assertEqual(key, pages.card_key(card(avatar="avatars/eddyxu.png", changes=[], firstChange=None), community, "r1"))
            self.assertEqual(key, pages.card_key(card(avatar="avatars/eddyxu.png", releases=[7, 8, 9]), community, "r1"))
            self.assertNotEqual(key, pages.card_key(card(avatar="avatars/eddyxu.png", releases=[1]), community, "r1"))
            self.assertNotEqual(key, pages.card_key(card(avatar="avatars/eddyxu.png", commits=740), community, "r1"))
            self.assertNotEqual(key, pages.card_key(base, community, "r2"))
            (community / "avatars/eddyxu.png").write_bytes(b"two")
            self.assertNotEqual(key, pages.card_key(base, community, "r1"))

    def test_roster_preview_shows_one_card_per_tier(self):
        roster = [card(id="a", tier="contributor", no=3), card(id="b", tier="pmc", no=2),
                  card(id="c", tier="maintainer", no=9), card(id="d", tier="pmc", no=1)]
        self.assertEqual(pages.roster_picks(roster), ["d", "c", "a"])
        self.assertEqual(pages.roster_picks(roster[:2]), [])

    def test_images_are_skipped_on_serve(self):
        with mock.patch.dict(os.environ, {pages.ENV: ""}):
            pages.on_startup("serve", False)
            self.assertIsNone(pages._mode())
            pages.on_startup("gh-deploy", False)
            self.assertEqual(pages._mode(), "try")
        with mock.patch.dict(os.environ, {pages.ENV: "1"}):
            pages.on_startup("serve", False)
            self.assertEqual(pages._mode(), "require")



class CardPageBuildTests(unittest.TestCase):
    """Builds a small site with the theme and the hook: a page per card."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        community = root / "src/community"
        community.mkdir(parents=True)
        (root / "src/index.md").write_text("# Home\n")
        (community / "contributors.md").write_text((DOCS_DIR / "src/community/contributors.md").read_text())
        cards_ = [card(), card(id="hui-zhang", login=None, name='Hui "<x>" Zhang', no=16), card(id="Bad/Id")]
        (community / "contributors.json").write_text(json.dumps({"cards": cards_}))
        config = load_config(
            config_file=StringIO("nav:\n  - Home: index.md\n  - Community:\n      - community/contributors.md\n"),
            site_name="Lance",
            site_url="https://lance.org/",
            docs_dir=str(root / "src"),
            site_dir=str(root / "site"),
            theme={"name": None, "custom_dir": str(DOCS_DIR / "theme")},
            plugins=["search"],
            hooks=[str(DOCS_DIR / "hooks/contributor_pages.py")],
            markdown_extensions=["attr_list", "md_in_html", "tables", "toc"],
        )
        with mock.patch.dict(os.environ, {pages.ENV: "0"}), cls.assertLogs(cls, "mkdocs", "INFO") as logs:
            build(config)
        cls.logs = "\n".join(logs.output)
        cls.site = root / "site"

    def page(self, cid):
        return (self.site / "community/contributors" / cid / "index.html").read_text()

    def test_every_card_gets_a_page(self):
        self.assertEqual(
            sorted(p.name for p in (self.site / "community/contributors").iterdir()),
            ["eddyxu", "hui-zhang", "index.html"])
        self.assertIn("'Bad/Id' can't be a URL path", self.logs)

    def test_card_page_describes_the_card_for_link_previews(self):
        out = self.page("eddyxu")
        self.assertIn('<meta property="og:image" content="https://lance.org/community/contributors/eddyxu/og.jpg">', out)
        self.assertIn('<meta property="og:url" content="https://lance.org/community/contributors/eddyxu/">', out)
        self.assertIn('<meta property="og:title" content="Lei Xu · Lance contributor No. 0001">', out)
        self.assertIn('<meta property="og:type" content="profile">', out)
        self.assertIn('<meta name="twitter:card" content="summary_large_image">', out)
        self.assertIn('window.LC_CARD = "eddyxu"', out)
        self.assertIn('href="../../../assets/contributors.css"', out)   # paths from one folder down

    def test_names_are_escaped(self):
        out = self.page("hui-zhang")
        self.assertNotIn("<x>", out)
        self.assertIn('og:title" content="Hui &#34;&lt;x&gt;&#34; Zhang', out)

    def test_roster_keeps_its_own_preview(self):
        out = (self.site / "community/contributors/index.html").read_text()
        self.assertIn('<meta property="og:image" content="https://lance.org/community/contributors/og.jpg">', out)
        self.assertIn('<meta property="og:type" content="website">', out)
        self.assertIn('window.LC_CARD = ""', out)

    def test_card_pages_stay_out_of_search(self):
        index = json.loads((self.site / "search/search_index.json").read_text())
        locations = {d["location"].split("#")[0] for d in index["docs"]}
        self.assertIn("community/contributors/", locations)
        self.assertFalse([loc for loc in locations if loc.startswith("community/contributors/") and loc != "community/contributors/"])

    def test_card_view_shares_and_shows_card_addresses(self):
        script = (DOCS_DIR / "theme/assets/contributors.js").read_text()
        self.assertIn('(window.LC_SHARE_ROSTER || window.LC_ROSTER) + encodeURIComponent(card.id) + "/"', script)
        self.assertIn('setUrl(window.LC_ROSTER + encodeURIComponent(card.id) + "/")', script)


if __name__ == "__main__":
    unittest.main()
