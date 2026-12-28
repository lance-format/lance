// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-License-Identifier: MIT
// Adapted from Tantivy v0.24.2 simple tokenizer.
// Copyright (c) 2017-present Tantivy contributors.

use crate::word_marks::is_mark;
use crate::{Token, TokenStream, Tokenizer};

#[derive(Clone, Default)]
pub struct SimpleTokenizer {
    token: Token,
    alphanumeric_only: bool,
}

impl SimpleTokenizer {
    /// Split on every non-alphanumeric character, as used by historical full-text indices.
    ///
    /// ```
    /// use lance_tokenizer::{SimpleTokenizer, TextAnalyzer};
    ///
    /// let mut analyzer = TextAnalyzer::from(SimpleTokenizer::alphanumeric_only());
    /// let mut stream = analyzer.token_stream("nai\u{308}ve");
    /// assert!(stream.advance());
    /// assert_eq!(stream.token().text, "nai");
    /// assert!(stream.advance());
    /// assert_eq!(stream.token().text, "ve");
    /// ```
    pub fn alphanumeric_only() -> Self {
        Self {
            alphanumeric_only: true,
            ..Self::default()
        }
    }
}

pub struct SimpleTokenStream<'a> {
    text: &'a str,
    pos: usize,
    token: &'a mut Token,
    alphanumeric_only: bool,
}

impl Tokenizer for SimpleTokenizer {
    type TokenStream<'a> = SimpleTokenStream<'a>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        self.token.reset();
        SimpleTokenStream {
            text,
            pos: 0,
            token: &mut self.token,
            alphanumeric_only: self.alphanumeric_only,
        }
    }
}

impl TokenStream for SimpleTokenStream<'_> {
    fn advance(&mut self) -> bool {
        self.token.text.clear();
        self.token.position = self.token.position.wrapping_add(1);
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        let mut pos = self.pos;

        // Skip non-alphanumeric bytes with an ASCII fast path.
        while pos < len {
            let b = bytes[pos];
            if b < 0x80 {
                if b.is_ascii_alphanumeric() {
                    let offset_from = pos;
                    pos += 1;
                    while pos < len {
                        let nb = bytes[pos];
                        if nb < 0x80 {
                            if nb.is_ascii_alphanumeric() {
                                pos += 1;
                            } else {
                                break;
                            }
                        } else {
                            let ch = self.text[pos..].chars().next().expect("valid utf8");
                            if ch.is_alphanumeric() || (!self.alphanumeric_only && is_mark(ch)) {
                                pos += ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    self.pos = pos;
                    self.token.offset_from = offset_from;
                    self.token.offset_to = pos;
                    self.token.text.push_str(&self.text[offset_from..pos]);
                    return true;
                }
                pos += 1;
            } else {
                let ch = self.text[pos..].chars().next().expect("valid utf8");
                if ch.is_alphanumeric() && (self.alphanumeric_only || !is_mark(ch)) {
                    let offset_from = pos;
                    pos += ch.len_utf8();
                    while pos < len {
                        let nb = bytes[pos];
                        if nb < 0x80 {
                            if nb.is_ascii_alphanumeric() {
                                pos += 1;
                            } else {
                                break;
                            }
                        } else {
                            let ch2 = self.text[pos..].chars().next().expect("valid utf8");
                            if ch2.is_alphanumeric() || (!self.alphanumeric_only && is_mark(ch2)) {
                                pos += ch2.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    self.pos = pos;
                    self.token.offset_from = offset_from;
                    self.token.offset_to = pos;
                    self.token.text.push_str(&self.text[offset_from..pos]);
                    return true;
                }
                pos += ch.len_utf8();
            }
        }
        self.pos = len;
        false
    }

    fn token(&self) -> &Token {
        self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        self.token
    }
}
