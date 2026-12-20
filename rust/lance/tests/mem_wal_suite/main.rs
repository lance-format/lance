// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemWAL tests moved out of the `lance` lib-test unit. Each module keeps the
//! path it had under `src/dataset/mem_wal`.

mod memtable {
    mod batch_store {
        mod tests;
    }
}
mod scanner {
    mod fts_search {
        mod tombstone_tests;
    }
    mod overlay_tests;
    mod planner {
        mod integration_tests;
    }
}
mod write {
    mod stats {
        mod tests;
    }
    mod tests;
}
