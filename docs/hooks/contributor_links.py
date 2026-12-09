"""MkDocs hook: link roster handles to their contributor cards.

On the Maintainers and PMC pages, each GitHub handle in the roster table
becomes a link to that person's card on the Contributors page
(`community/contributors/?c=<handle>`), and a line under the table links to
the whole tier on the Contributor Roster. The tables themselves stay as they are written:
`maintainers.md` by hand, `pmc.md` from `pmc.yaml` (see `pmc_roster.py`, which
runs first).

Registered via `hooks:` in `mkdocs.yml`, after `pmc_roster.py`.
"""

import re

PAGES = {
    "community/maintainers.md": ("maintainer", "maintainers"),
    "community/pmc.md": ("pmc", "PMC members"),
}
HANDLE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$")


def _link_table(markdown):
    out, in_roster, col = [], False, None
    for line in markdown.splitlines():
        if line.startswith("## "):
            in_roster = line.strip() == "## Roster"
            col = None
        if in_roster and line.lstrip().startswith("|"):
            cells = line.strip().strip("|").split("|")
            names = [c.strip() for c in cells]
            if col is None and "GitHub Handle" in names:
                col = names.index("GitHub Handle")
            elif col is not None and col < len(cells) and HANDLE.match(names[col] or "-"):
                h = names[col]
                cells[col] = cells[col].replace(h, f"[{h}](../contributors/?c={h.lower()})", 1)
                line = "|" + "|".join(cells) + "|"
        out.append(line)
    return "\n".join(out)


def on_page_markdown(markdown, page, config, files):
    src = page.file.src_uri
    if src not in PAGES:
        return markdown
    tier, label = PAGES[src]
    markdown = _link_table(markdown)
    note = f"\nEach handle links to that person's contributor card. See all {label} together on the [Contributor Roster](../contributors/?tier={tier}#roster).\n"
    # the note goes right after the roster table
    lines = markdown.split("\n")
    in_roster, last_row = False, None
    for i, line in enumerate(lines):
        if line.startswith("## "):
            if in_roster:
                break
            in_roster = line.strip() == "## Roster"
        elif in_roster and line.lstrip().startswith("|"):
            last_row = i
    if last_row is not None:
        lines.insert(last_row + 1, note)
    return "\n".join(lines)
