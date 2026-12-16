// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark, is_nfc};

use crate::{Token, TokenFilter, TokenStream, Tokenizer};

pub fn is_mark(ch: char) -> bool {
    !ch.is_ascii() && is_combining_mark(ch)
}

/// Compose combining marks in words before applying case, stemming and ASCII folding.
/// The byte offsets still refer to the original input.
///
/// ```
/// use lance_tokenizer::{ComposeWordMarks, RawTokenizer, TextAnalyzer};
///
/// let mut analyzer = TextAnalyzer::builder(RawTokenizer::default())
///     .filter(ComposeWordMarks)
///     .build();
/// let mut stream = analyzer.token_stream("nai\u{308}ve");
/// assert!(stream.advance());
/// assert_eq!(stream.token().text, "naïve");
/// assert_eq!((stream.token().offset_from, stream.token().offset_to), (0, 7));
/// ```
#[derive(Clone)]
pub struct ComposeWordMarks;

impl TokenFilter for ComposeWordMarks {
    type Tokenizer<T: Tokenizer> = ComposedWords<T>;

    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        ComposedWords(tokenizer)
    }
}

/// Tokenizer or token stream produced by [`ComposeWordMarks`].
#[derive(Clone)]
pub struct ComposedWords<T>(T);

impl<T: Tokenizer> Tokenizer for ComposedWords<T> {
    type TokenStream<'a> = ComposedWords<T::TokenStream<'a>>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        ComposedWords(self.0.token_stream(text))
    }
}

impl<S: TokenStream> TokenStream for ComposedWords<S> {
    fn advance(&mut self) -> bool {
        if !self.0.advance() {
            return false;
        }
        let text = &mut self.0.token_mut().text;
        if !text.is_ascii() && text.chars().any(is_mark) && !is_nfc(text) {
            *text = text.nfc().collect();
        }
        true
    }

    fn token(&self) -> &Token {
        self.0.token()
    }

    fn token_mut(&mut self) -> &mut Token {
        self.0.token_mut()
    }
}
