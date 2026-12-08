// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-License-Identifier: MIT
// Adapted from Tantivy v0.24.2 whitespace tokenizer.
// Copyright (c) 2017-present Tantivy contributors.

use std::str::CharIndices;

use crate::{Token, TokenStream, Tokenizer};

#[derive(Clone, Default)]
pub struct WhitespaceTokenizer {
    token: Token,
}

pub struct WhitespaceTokenStream<'a> {
    text: &'a str,
    chars: CharIndices<'a>,
    token: &'a mut Token,
}

impl Tokenizer for WhitespaceTokenizer {
    type TokenStream<'a> = WhitespaceTokenStream<'a>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        self.token.reset();
        WhitespaceTokenStream {
            text,
            chars: text.char_indices(),
            token: &mut self.token,
        }
    }
}

impl WhitespaceTokenStream<'_> {
    fn search_token_end(&mut self) -> usize {
        (&mut self.chars)
            .filter(|(_, c)| c.is_whitespace())
            .map(|(offset, _)| offset)
            .next()
            .unwrap_or(self.text.len())
    }
}

impl TokenStream for WhitespaceTokenStream<'_> {
    fn advance(&mut self) -> bool {
        self.token.text.clear();
        self.token.position = self.token.position.wrapping_add(1);
        while let Some((offset_from, c)) = self.chars.next() {
            if !c.is_whitespace() {
                let offset_to = self.search_token_end();
                self.token.offset_from = offset_from;
                self.token.offset_to = offset_to;
                self.token.text.push_str(&self.text[offset_from..offset_to]);
                return true;
            }
        }
        false
    }

    fn token(&self) -> &Token {
        self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        self.token
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TextAnalyzer;

    fn collect_tokens(text: &str) -> Vec<(String, usize, usize)> {
        let mut analyzer = TextAnalyzer::builder(WhitespaceTokenizer::default()).build();
        let mut stream = analyzer.token_stream(text);
        let mut tokens = Vec::new();
        stream.process(&mut |token| {
            tokens.push((token.text.clone(), token.offset_from, token.offset_to))
        });
        tokens
    }

    #[test]
    fn test_unicode_whitespace_separates_tokens() {
        // U+3000 ideographic space and U+00A0 no-break space are the separators
        // used in CJK and French text respectively; ASCII-only splitting left
        // each sentence as a single token.
        let text = "海淀\u{3000}北京\u{00a0}上海";
        let expected = vec![
            ("海淀".to_string(), 0, "海淀".len()),
            (
                "北京".to_string(),
                "海淀\u{3000}".len(),
                "海淀\u{3000}北京".len(),
            ),
            (
                "上海".to_string(),
                "海淀\u{3000}北京\u{00a0}".len(),
                text.len(),
            ),
        ];
        assert_eq!(collect_tokens(text), expected);
    }

    #[test]
    fn test_ascii_whitespace_separates_tokens() {
        assert_eq!(
            collect_tokens("a b\tc\nd"),
            vec![
                ("a".to_string(), 0, 1),
                ("b".to_string(), 2, 3),
                ("c".to_string(), 4, 5),
                ("d".to_string(), 6, 7),
            ]
        );
    }
}
