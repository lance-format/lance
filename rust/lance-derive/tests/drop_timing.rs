// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The rewritten methods must hold and drop their arguments exactly as `async_trait` does.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

/// Records its name when dropped.
struct Noisy(&'static str, Arc<Mutex<Vec<&'static str>>>);

impl Drop for Noisy {
    fn drop(&mut self) {
        self.1.lock().unwrap().push(self.0);
    }
}

#[async_trait::async_trait]
trait Observe {
    /// Returns what had been dropped by the time the body ran.
    async fn run(
        &self,
        first: Noisy,
        second: Noisy,
        log: Arc<Mutex<Vec<&'static str>>>,
    ) -> Vec<&'static str>;

    /// The same, with the second argument bound to `_`.
    async fn run_wild(
        &self,
        first: Noisy,
        _: Noisy,
        log: Arc<Mutex<Vec<&'static str>>>,
    ) -> Vec<&'static str>;
}

struct Original;
struct Rewritten;

#[async_trait::async_trait]
impl Observe for Original {
    async fn run(
        &self,
        _first: Noisy,
        second: Noisy,
        log: Arc<Mutex<Vec<&'static str>>>,
    ) -> Vec<&'static str> {
        let seen = log.lock().unwrap().clone();
        drop(second);
        seen
    }

    async fn run_wild(
        &self,
        first: Noisy,
        _: Noisy,
        log: Arc<Mutex<Vec<&'static str>>>,
    ) -> Vec<&'static str> {
        let seen = log.lock().unwrap().clone();
        drop(first);
        seen
    }
}

#[lance_derive::async_trait]
impl Observe for Rewritten {
    async fn run(
        &self,
        _first: Noisy,
        second: Noisy,
        log: Arc<Mutex<Vec<&'static str>>>,
    ) -> Vec<&'static str> {
        let seen = log.lock().unwrap().clone();
        drop(second);
        seen
    }

    async fn run_wild(
        &self,
        first: Noisy,
        _: Noisy,
        log: Arc<Mutex<Vec<&'static str>>>,
    ) -> Vec<&'static str> {
        let seen = log.lock().unwrap().clone();
        drop(first);
        seen
    }
}

fn ready<T>(mut future: Pin<Box<dyn Future<Output = T> + Send + '_>>) -> T {
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected Pending"),
    }
}

/// What the body saw dropped, then the full drop order once the future is gone.
fn observe(subject: &dyn Observe, wild: bool) -> (Vec<&'static str>, Vec<&'static str>) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let (first, second) = (Noisy("first", log.clone()), Noisy("second", log.clone()));
    let seen = if wild {
        ready(subject.run_wild(first, second, log.clone()))
    } else {
        ready(subject.run(first, second, log.clone()))
    };
    let order = log.lock().unwrap().clone();
    (seen, order)
}

#[test]
fn unused_owned_argument_lives_until_the_body_has_run() {
    for wild in [false, true] {
        let (seen, _) = observe(&Rewritten, wild);
        assert!(seen.is_empty(), "dropped before the body ran: {seen:?}");
    }
}

#[test]
fn arguments_drop_in_the_same_order_as_async_trait() {
    for wild in [false, true] {
        assert_eq!(observe(&Original, wild), observe(&Rewritten, wild));
    }
}
