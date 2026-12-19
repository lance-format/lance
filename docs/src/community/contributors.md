---
template: contributors.html
sidenav: feature
title: Contributor Roster
description: A contributor card for everyone on the Lance record, from first-time contributors to maintainers and PMC members.
---

# Contributor Roster

Everyone who has made a contribution to Lance is a contributor, and a contribution is not limited to code:
adopting Lance, reporting bugs, reviewing code, giving talks, organizing events, design and documentation all count.
See [Lance Community Governance](./index.md#contributors) for everything that counts, and for what each tier means.

This roster has a card for every contributor on the public record: everyone who has landed a change in Lance
or one of its [subprojects](./index.md#subprojects), and every [maintainer](./maintainers.md) and [PMC member](./pmc.md),
numbered in the order they first showed up.
Cards are built from the public history of [lance-format/lance](https://github.com/lance-format/lance),
every subproject and incubating subproject listed on the [governance](./index.md#subprojects) page,
and the Maintainer and PMC rosters, and are updated each time the site is published.
<span data-lc-summary></span>

## Roster

<div class="lc lc-roster">
  <div class="lc-find__controls">
    <label class="lc-search">
      <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
      <input type="search" placeholder="Name, handle, title or part of Lance" autocomplete="off" spellcheck="false" data-lc-query aria-label="Search contributors">
    </label>
    <div class="lc-chips" role="group" aria-label="Filter by tier" data-lc-tiers>
      <button type="button" class="active" data-tier="">All</button>
      <button type="button" data-tier="pmc">PMC</button>
      <button type="button" data-tier="maintainer">Maintainers</button>
      <button type="button" data-tier="contributor">Contributors</button>
    </div>
    <div class="lc-chips lc-sort" role="group" aria-label="Sort" data-lc-sort>
      <button type="button" class="active" data-sort="no">No.</button>
      <button type="button" data-sort="name">A–Z</button>
    </div>
  </div>
  <div class="lc-roster__bar">
    <nav class="lc-letters" aria-label="Jump to a letter" data-lc-letters></nav>
    <button class="lc-random" type="button" data-lc-random>Random card</button>
  </div>
  <p class="lc-find__count" data-lc-count></p>
  <ol class="lc-list" data-lc-list></ol>
  <button class="ld-btn ld-btn--outline lc-more" type="button" data-lc-more hidden></button>
  <p class="lc-empty" data-lc-empty hidden>Nobody by that name yet.</p>
</div>

## Reading a Card

- **Tier**: contributors have a plain card, maintainers a silver-framed card,
  and PMC members their knight across the card in purple foil.
- **Title**: the part of Lance their changes land in most (see [Titles](#titles)).
- **Columns**: one column for each part of Lance, always in the same order.
  Each column is a stack of pages, the way Lance stores data, and its height follows how many of their changes landed there.
- **Back**: click a card to turn it over. The back shows the Lance Ladder (when they became a contributor, maintainer and PMC member),
  their first change, and a bar for every release they are in.

### Titles

Every card carries a title for the part of Lance its owner's changes land in most.

| Title | Changes land mostly in |
|-------|------------------------|
| Format Smith | File and table format |
| Index Ranger | Indexes and search |
| Encoding Alchemist | Encodings |
| Query Tactician | The query engine |
| Storage Scout | Storage, namespaces and catalogs |
| Polyglot Herald | Python, Java and C++, including the C and Go bindings |
| Envoy | Integrations: Spark, Ray, DuckDB, Trino, Flink, Hugging Face and more |
| Chronicler | Documentation |
| Armorer | Build, tests and tooling |
| Knight of the Round Table | Many parts of Lance, none above the rest |
| Banner Bearer | Outside the codebase: maintainers and PMC members with no commits yet |

## Your Card

Your card appears once your first change is merged, or when you join the Maintainer or PMC roster; see [Contributing](./contributing.md) to get started.
To correct or remove your card, [open an issue](https://github.com/lance-format/lance/issues/new?title=Contributor+card%3A+&body=GitHub+login%3A+).
