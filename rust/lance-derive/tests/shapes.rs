// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shapes of impl the macro rewrites; each must behave as under `async_trait`.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

fn ready<T>(mut future: Pin<Box<dyn Future<Output = T> + Send + '_>>) -> T {
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected Pending"),
    }
}

#[lance_derive::async_trait]
trait Describe {
    async fn describe(&self, prefix: &str, ignored: u32) -> String;
}

struct Wrapper<T>(T);

#[lance_derive::async_trait]
impl<T: std::fmt::Debug + Send + Sync> Describe for Wrapper<T> {
    async fn describe(&self, prefix: &str, _: u32) -> String {
        format!("{prefix}{:?}", self.0)
    }
}

#[test]
fn generic_impl_with_an_unnamed_argument() {
    let subject: &dyn Describe = &Wrapper(7u8);
    assert_eq!(ready(subject.describe("n=", 0)), "n=7");
}

#[async_trait::async_trait]
trait Lookup {
    async fn get(&self, key: &str) -> &str;
    async fn find(&self, key: &str) -> Option<&str>;
}

struct Store(String);

#[lance_derive::async_trait]
impl Lookup for Store {
    async fn get(&self, _key: &str) -> &str {
        &self.0
    }

    async fn find(&self, key: &str) -> Option<&str> {
        (key == self.0).then_some(self.0.as_str())
    }
}

#[test]
fn output_borrowing_from_self_outlives_other_arguments() {
    let store = Store("k".to_string());
    let got = {
        let key = String::from("other");
        ready(store.get(&key))
    };
    assert_eq!(got, "k");
    let found = {
        let key = String::from("k");
        ready(store.find(&key))
    };
    assert_eq!(found, Some("k"));
}
