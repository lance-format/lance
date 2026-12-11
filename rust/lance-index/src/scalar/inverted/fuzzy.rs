// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use super::query::{Operator, Tokens};

struct SourceGroup<'a> {
    id: u32,
    position: u32,
    terms: Vec<&'a str>,
}

/// Select a fuzzy leaf's vocabulary from its searchable dictionaries. Each
/// selected (term, logical group) consumes one slot. Multi-group conjunctions
/// share the cap in rounds, preferring present exact terms within each group.
/// Other leaves retain their query-order, lexicographic prefixes.
///
/// `prefix` returns at most the requested number of distinct lexical matches
/// across all source alternatives in a group. `contains` tests exact membership
/// independently because an exact term may fall outside that prefix.
#[doc(hidden)]
pub fn select_fuzzy_terms<E>(
    tokens: &Tokens,
    operator: Operator,
    phrase: bool,
    budget: usize,
    mut contains: impl FnMut(u32, &str) -> bool,
    mut prefix: impl FnMut(u32, &[&str], usize) -> Result<BTreeSet<String>, E>,
) -> Result<Tokens, E> {
    let mut groups = BTreeMap::new();
    for idx in 0..tokens.len() {
        let group = tokens.position_for_query(idx, phrase);
        groups
            .entry(group)
            .or_insert_with(|| SourceGroup {
                id: group,
                position: tokens.position(idx),
                terms: Vec::new(),
            })
            .terms
            .push(tokens.get_token(idx));
    }
    let mut groups: Vec<_> = groups.into_values().collect();
    for group in &mut groups {
        group.terms.sort_unstable();
        group.terms.dedup();
    }
    let fair = operator == Operator::And && !phrase && groups.len() > 1;
    let mut selected = Vec::new();
    if fair {
        // A lexical group key breaks ties independently of the order of the AND.
        // Equal keys describe identical alternatives; keep their original order.
        groups.sort_by(|a, b| a.terms.cmp(&b.terms));
        let mut winners = BinaryHeap::<(usize, usize, String)>::new();
        for (ordinal, group) in groups.iter().enumerate() {
            // Once full, a later group can only displace a term with a strictly
            // worse round. There is no need to fetch its entire lexical prefix.
            let limit = if winners.len() == budget {
                winners.peek().map_or(0, |worst| worst.0)
            } else {
                budget
            };
            if limit == 0 {
                break;
            }
            let mut candidates = prefix(group.id, &group.terms, limit)?;
            let exact = group
                .terms
                .iter()
                .copied()
                .filter(|term| contains(group.id, term))
                .take(limit)
                .map(str::to_owned)
                .collect::<Vec<_>>();
            for term in &exact {
                candidates.remove(term);
            }
            for (round, term) in exact.into_iter().chain(candidates).take(limit).enumerate() {
                if winners.len() == budget {
                    if round >= winners.peek().unwrap().0 {
                        break;
                    }
                    winners.pop();
                }
                winners.push((round, ordinal, term));
            }
        }
        for (_, ordinal, term) in winners {
            let group = &groups[ordinal];
            selected.push((group.id, group.position, term));
        }
        selected.sort_unstable();
    } else {
        for group in groups {
            let remaining = budget - selected.len();
            if remaining == 0 {
                break;
            }
            selected.extend(
                prefix(group.id, &group.terms, remaining)?
                    .into_iter()
                    .map(|term| (group.id, group.position, term)),
            );
        }
    }
    let mut terms = Vec::with_capacity(selected.len());
    let mut positions = Vec::with_capacity(selected.len());
    let mut groups = Vec::with_capacity(selected.len());
    for (group, position, term) in selected {
        terms.push(term);
        positions.push(position);
        groups.push(group);
    }
    Ok(
        Tokens::with_positions(terms, positions, tokens.token_type().clone())
            .with_term_groups(groups),
    )
}
