// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-License-Identifier: MIT
// Adapted from Tantivy v0.24.2 stop-word filter.
// Copyright (c) 2017-present Tantivy contributors.

#[path = "stop_word_filter/stopwords.rs"]
mod stopwords;

#[path = "stop_word_filter/greek.rs"]
mod greek;

#[path = "stop_word_filter/cjk.rs"]
mod cjk;

#[cfg(test)]
#[path = "stop_word_filter/russian_tests.rs"]
mod russian_tests;

#[path = "stop_word_filter/latin.rs"]
mod latin;

#[path = "stop_word_filter/tamil.rs"]
mod tamil;

#[path = "stop_word_filter/arabic.rs"]
mod arabic;

#[path = "stop_word_filter/korean.rs"]
mod korean;

use std::collections::HashSet;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use crate::{Language, Token, TokenFilter, TokenStream, Tokenizer};

#[derive(Clone, Default)]
struct FxBuildHasher;

struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
        }
        let rem = chunks.remainder();
        if rem.len() >= 4 {
            let word = u32::from_ne_bytes(rem[..4].try_into().expect("4-byte slice")) as u64;
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            for &b in &rem[4..] {
                h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
            }
        } else {
            for &b in rem {
                h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
            }
        }
        self.0 = h;
    }
}

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher(0)
    }
}

struct StopWordSet {
    words: HashSet<String, FxBuildHasher>,
    max_len: usize,
    // Bit `n` (for n < 64) is set iff the set contains a stop word of byte length `n`.
    len_mask: u64,
}

impl StopWordSet {
    fn from_iter<W: IntoIterator<Item = String>>(words: W) -> Self {
        let mut set = HashSet::with_hasher(FxBuildHasher);
        let mut max_len = 0usize;
        let mut len_mask = 0u64;
        for w in words {
            let len = w.len();
            if len > max_len {
                max_len = len;
            }
            if len < 64 {
                len_mask |= 1u64 << len;
            }
            set.insert(w);
        }
        Self {
            words: set,
            max_len,
            len_mask,
        }
    }

    #[inline]
    fn contains(&self, word: &str) -> bool {
        let len = word.len();
        if len > self.max_len || (len < 64 && (self.len_mask & (1u64 << len)) == 0) {
            return false;
        }
        self.words.contains(word)
    }
}

fn all_stop_words() -> impl Iterator<Item = &'static str> {
    [
        arabic::ARABIC,
        stopwords::DANISH,
        stopwords::DUTCH,
        // Keep the full list's pronoun coverage while preserving meaningful terms.
        latin::ENGLISH,
        stopwords::FINNISH,
        stopwords::FRENCH,
        stopwords::GERMAN,
        greek::GREEK,
        stopwords::HUNGARIAN,
        stopwords::ITALIAN,
        stopwords::NORWEGIAN,
        stopwords::PORTUGUESE,
        latin::ROMANIAN,
        stopwords::RUSSIAN,
        stopwords::SPANISH,
        stopwords::SWEDISH,
        tamil::TAMIL,
        latin::TURKISH,
        cjk::CHINESE,
        cjk::JAPANESE,
        korean::KOREAN,
    ]
    .into_iter()
    .flat_map(|words| words.iter().copied())
    .filter(|word| !cjk::UNION_EXCLUSIONS.contains(word))
    .filter(|word| !latin::UNION_EXCLUSIONS.contains(word))
    .filter(|word| !arabic::UNION_EXCLUSIONS.contains(word))
    .filter(|word| !greek::UNION_EXCLUSIONS.contains(word))
}

#[derive(Clone)]
pub struct StopWordFilter {
    words: Arc<StopWordSet>,
}

impl StopWordFilter {
    pub fn new(language: Language) -> Option<Self> {
        let words = match language {
            Language::Arabic => arabic::ARABIC,
            Language::Danish => stopwords::DANISH,
            Language::Dutch => stopwords::DUTCH,
            // Retain common pronouns without dropping content and negation.
            Language::English => latin::ENGLISH,
            Language::Finnish => stopwords::FINNISH,
            Language::French => stopwords::FRENCH,
            Language::German => stopwords::GERMAN,
            Language::Greek => greek::GREEK,
            Language::Hungarian => stopwords::HUNGARIAN,
            Language::Italian => stopwords::ITALIAN,
            Language::Norwegian => stopwords::NORWEGIAN,
            Language::Portuguese => stopwords::PORTUGUESE,
            Language::Romanian => latin::ROMANIAN,
            Language::Russian => stopwords::RUSSIAN,
            Language::Spanish => stopwords::SPANISH,
            Language::Swedish => stopwords::SWEDISH,
            Language::Tamil => tamil::TAMIL,
            Language::Turkish => latin::TURKISH,
        };
        Some(Self::remove(words.iter().map(|word| (*word).to_owned())))
    }

    pub fn all() -> Self {
        Self::remove(all_stop_words().map(str::to_owned))
    }

    pub fn remove<W: IntoIterator<Item = String>>(words: W) -> Self {
        Self {
            words: Arc::new(StopWordSet::from_iter(words)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::all_stop_words;
    use crate::StopWordFilter;
    use std::collections::HashSet;

    #[test]
    fn test_external_stop_word_lists_are_available() {
        let words = all_stop_words().collect::<HashSet<_>>();
        for word in ["إلى", "και", "acesta", "அவர்", "ama", "的", "ある", "그리고"]
        {
            assert!(
                words.contains(word),
                "built-in stop words should contain {word}"
            );
        }
    }

    #[test]
    fn test_language_stop_word_lists_are_available() {
        for (language, word) in [
            (crate::Language::Arabic, "إلى"),
            (crate::Language::Greek, "και"),
            (crate::Language::Romanian, "acesta"),
            (crate::Language::Tamil, "அவர்"),
            (crate::Language::Turkish, "ama"),
        ] {
            let filter = StopWordFilter::new(language).unwrap();
            assert!(
                filter.words.contains(word),
                "{language:?} should contain {word}"
            );
        }
    }
}

impl TokenFilter for StopWordFilter {
    type Tokenizer<T: Tokenizer> = StopWordFilterWrapper<T>;

    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        StopWordFilterWrapper {
            words: self.words,
            inner: tokenizer,
        }
    }
}

#[derive(Clone)]
pub struct StopWordFilterWrapper<T> {
    words: Arc<StopWordSet>,
    inner: T,
}

impl<T: Tokenizer> Tokenizer for StopWordFilterWrapper<T> {
    type TokenStream<'a> = StopWordFilterStream<'a, T::TokenStream<'a>>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        StopWordFilterStream {
            words: self.words.as_ref(),
            tail: self.inner.token_stream(text),
        }
    }
}

pub struct StopWordFilterStream<'a, T> {
    words: &'a StopWordSet,
    tail: T,
}

impl<T> StopWordFilterStream<'_, T> {
    #[inline]
    fn predicate(&self, token: &Token) -> bool {
        !self.words.contains(token.text.as_str())
    }
}

impl<T: TokenStream> TokenStream for StopWordFilterStream<'_, T> {
    fn advance(&mut self) -> bool {
        while self.tail.advance() {
            if self.predicate(self.tail.token()) {
                return true;
            }
        }
        false
    }

    fn token(&self) -> &Token {
        self.tail.token()
    }

    fn token_mut(&mut self) -> &mut Token {
        self.tail.token_mut()
    }
}
