# lance-index-plugins

Prototype. Lance's BTREE, RTREE, FTS and IVF_RQ indices, wrapped as plugins of
[`lance-index-api`](../lance-index-api). The algorithms and files are the ones
Lance uses today, so segments can be read and written either way. See the
[design](../../docs/design/pluggable_indices.md).

A real split would move the algorithms into these crates. This one exists to
test the contract against real indices.
