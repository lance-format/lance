// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lint levels written on a method must hold for the rewritten method as they did before.

#![deny(unfulfilled_lint_expectations)]

#[async_trait::async_trait]
trait Quiet {
    async fn quiet(&self) -> u32;
}

struct Subject;

#[lance_derive::async_trait]
impl Quiet for Subject {
    #[expect(unused_variables)]
    async fn quiet(&self) -> u32 {
        let unused = 1;
        2
    }
}

#[test]
fn an_expectation_on_a_method_is_fulfilled_once() {
    drop(Subject.quiet());
}
