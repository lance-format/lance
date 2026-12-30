// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! An `#[instrument]`ed method must open the same span as under `async_trait`.

use std::fmt::{Debug, Write};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber, instrument};

/// Logs each span's name, level, target and fields, and what happens inside it.
#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<String>>>);

struct Fields<'a>(&'a mut String);

impl Visit for Fields<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        write!(self.0, " {field}={value:?}").unwrap();
    }
}

impl Recorder {
    fn push(&self, line: String) {
        self.0.lock().unwrap().push(line);
    }
}

impl Subscriber for Recorder {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let metadata = span.metadata();
        let mut line = format!(
            "new {} {} {} declares {}:",
            metadata.name(),
            metadata.level(),
            metadata.target(),
            metadata.fields()
        );
        span.record(&mut Fields(&mut line));
        self.push(line);
        Id::from_u64(1)
    }

    fn event(&self, event: &Event<'_>) {
        let mut line = format!("event {}", event.metadata().level());
        event.record(&mut Fields(&mut line));
        self.push(line);
    }

    fn enter(&self, _: &Id) {
        self.push("enter".to_string());
    }

    fn exit(&self, _: &Id) {
        self.push("exit".to_string());
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}
}

#[async_trait::async_trait]
trait Traced {
    async fn bare(&self, count: u32, label: &str) -> u32;
    async fn skipping_all(&mut self, count: u32) -> u32;
    async fn with_fields(&self, count: u32, label: &str) -> u32;
    async fn named(&self) -> u32;
    async fn named_by_literal(&self) -> u32;
    async fn returning(&self, count: u32) -> Result<u32, String>;
    async fn unnamed_argument(&self, _: u32, _: &str) -> u32;
}

/// Implements `Traced` with the given `async_trait`, so both impls have the same source.
macro_rules! traced {
    ($name:ident, $($async_trait:tt)+) => {
        #[derive(Debug)]
        struct $name(u32);

        #[$($async_trait)+]
        impl Traced for $name {
            #[instrument]
            async fn bare(&self, count: u32, label: &str) -> u32 {
                tracing::info!(label, "body");
                count
            }

            #[instrument(skip_all)]
            async fn skipping_all(&mut self, count: u32) -> u32 {
                self.0 += count;
                self.0
            }

            #[tracing::instrument(level = "debug", skip(self), fields(name = label, own = self.0))]
            async fn with_fields(&self, count: u32, label: &str) -> u32 {
                count + label.len() as u32
            }

            #[instrument(level = "trace", name = "Custom::name", skip_all)]
            async fn named(&self) -> u32 {
                self.0
            }

            #[instrument("literal", target = "elsewhere", skip_all)]
            async fn named_by_literal(&self) -> u32 {
                self.0
            }

            #[instrument(skip(self), ret, err)]
            async fn returning(&self, count: u32) -> Result<u32, String> {
                if count == 0 {
                    return Err("zero".to_string());
                }
                Ok(count)
            }

            #[instrument(skip(self))]
            async fn unnamed_argument(&self, _: u32, _: &str) -> u32 {
                self.0
            }
        }
    };
}

traced!(Original, async_trait::async_trait);
traced!(Rewritten, lance_derive::async_trait);

fn ready<T>(mut future: Pin<Box<dyn Future<Output = T> + Send + '_>>) -> T {
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("unexpected Pending"),
    }
}

fn spans(call: impl FnOnce()) -> Vec<String> {
    let recorder = Recorder::default();
    tracing::subscriber::with_default(recorder.clone(), call);
    recorder.0.lock().unwrap().clone()
}

type Call = fn(&mut dyn Traced);

#[test]
fn spans_match_async_trait() {
    let calls: [(&str, Call); 8] = [
        ("bare", |s| assert_eq!(ready(s.bare(3, "l")), 3)),
        ("skipping_all", |s| assert_eq!(ready(s.skipping_all(3)), 4)),
        ("with_fields", |s| {
            assert_eq!(ready(s.with_fields(3, "l")), 4)
        }),
        ("Custom::name", |s| assert_eq!(ready(s.named()), 1)),
        ("literal", |s| assert_eq!(ready(s.named_by_literal()), 1)),
        ("returning", |s| assert_eq!(ready(s.returning(3)), Ok(3))),
        ("returning", |s| assert!(ready(s.returning(0)).is_err())),
        ("unnamed_argument", |s| {
            assert_eq!(ready(s.unnamed_argument(3, "l")), 1)
        }),
    ];
    for (name, call) in calls {
        let original = spans(|| call(&mut Original(1)));
        let rewritten = spans(|| call(&mut Rewritten(1)));
        assert!(
            rewritten[0].starts_with(&format!("new {name} ")),
            "{rewritten:?}"
        );
        assert_eq!(
            original,
            rewritten
                .iter()
                .map(|line| line.replace("Rewritten", "Original"))
                .collect::<Vec<_>>()
        );
    }
}
