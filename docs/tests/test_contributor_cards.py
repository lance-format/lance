"""Tests for the contributor cards: the data build and the roster links."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

DOCS_DIR = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, DOCS_DIR / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cards = _load("contributor_cards", "scripts/contributor_cards.py")
links = _load("contributor_links", "hooks/contributor_links.py")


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
        self.assertEqual((pmc["title"], pmc["commits"], pmc["changes"]), (cards.BANNER, 0, []))
        self.assertEqual(pmc["first"], "2025-11-17")   # numbered by when they joined a roster
        self.assertEqual((pmc["maintainerDate"], pmc["pmcDate"]), ("NOV 2025", "NOV 2026"))
        self.assertFalse(pmc["founding"])              # founding only counts for their current tier
        self.assertEqual(pmc["roles"], "Apache Foo PMC Member")
        self.assertEqual(pmc["logo"], "cards/lancedb.svg")
        self.assertFalse(made["founder"]["founding"])  # cards.yaml opt-out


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


if __name__ == "__main__":
    unittest.main()
