// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::mem;

use crate::{Token, TokenFilter, TokenStream, Tokenizer};

/// Identifier splitting behavior used when building and querying an index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum WordDelimiterVersion {
    /// Preserve the released behavior that leaves single trimmed subwords unsplit.
    V1,
    /// Emit single trimmed subwords, including `init` from `__init__`.
    #[default]
    V2,
}

/// Splits code identifiers into subword tokens.
///
/// Leading and trailing underscores are removed from subwords. The original
/// identifier can be preserved at the first subword position. Plain identifiers
/// and tokens containing only underscores are passed through unchanged.
/// This is the default [`WordDelimiterVersion::V2`] behavior. Select
/// [`WordDelimiterVersion::V1`] with [`Self::with_version`] for an existing index
/// built with the legacy splitter.
///
/// # Examples
///
/// ```
/// use lance_tokenizer::{CodeLexTokenizer, TextAnalyzer, TokenStream, WordDelimiterFilter};
///
/// let mut analyzer = TextAnalyzer::builder(CodeLexTokenizer::new(false))
///     .filter(WordDelimiterFilter::new(true, true))
///     .build();
/// let mut stream = analyzer.token_stream("parseHTML2JSON");
///
/// let mut tokens = Vec::new();
/// stream.process(&mut |token| tokens.push(token.text.clone()));
/// assert_eq!(tokens, vec!["parseHTML2JSON", "parse", "HTML", "2", "JSON"]);
/// ```
#[derive(Clone)]
pub struct WordDelimiterFilter {
    preserve_original: bool,
    split_on_numerics: bool,
    version: WordDelimiterVersion,
}

impl WordDelimiterFilter {
    pub fn new(preserve_original: bool, split_on_numerics: bool) -> Self {
        Self {
            preserve_original,
            split_on_numerics,
            version: WordDelimiterVersion::default(),
        }
    }

    /// Select the splitting behavior used to build the index being queried.
    ///
    /// ```
    /// use lance_tokenizer::{WordDelimiterFilter, WordDelimiterVersion};
    /// let filter = WordDelimiterFilter::new(false, true)
    ///     .with_version(WordDelimiterVersion::V1);
    /// ```
    pub fn with_version(mut self, version: WordDelimiterVersion) -> Self {
        self.version = version;
        self
    }
}

impl TokenFilter for WordDelimiterFilter {
    type Tokenizer<T: Tokenizer> = WordDelimiterFilterWrapper<T>;

    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        WordDelimiterFilterWrapper {
            tokenizer,
            preserve_original: self.preserve_original,
            split_on_numerics: self.split_on_numerics,
            version: self.version,
        }
    }
}

#[derive(Clone)]
/// Tokenizer wrapper produced by [`WordDelimiterFilter`].
pub struct WordDelimiterFilterWrapper<T> {
    tokenizer: T,
    preserve_original: bool,
    split_on_numerics: bool,
    version: WordDelimiterVersion,
}

impl<T: Tokenizer> Tokenizer for WordDelimiterFilterWrapper<T> {
    type TokenStream<'a> = WordDelimiterTokenStream<T::TokenStream<'a>>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        WordDelimiterTokenStream {
            tail: self.tokenizer.token_stream(text),
            current: Token::default(),
            pending: VecDeque::new(),
            preserve_original: self.preserve_original,
            split_on_numerics: self.split_on_numerics,
            version: self.version,
            position_offset: 0,
            parts: Vec::new(),
            spare_texts: Vec::new(),
        }
    }
}

/// Token stream produced by [`WordDelimiterFilterWrapper`].
pub struct WordDelimiterTokenStream<T> {
    tail: T,
    current: Token,
    pending: VecDeque<Token>,
    preserve_original: bool,
    split_on_numerics: bool,
    version: WordDelimiterVersion,
    position_offset: usize,
    parts: Vec<(usize, usize)>,
    spare_texts: Vec<String>,
}

fn is_identifier_text(text: &str) -> bool {
    text.chars().any(|ch| ch == '_' || ch.is_alphanumeric())
}

fn split_identifier(text: &str, split_on_numerics: bool, pieces: &mut Vec<(usize, usize)>) {
    pieces.clear();
    let mut segment_start = None;
    for (offset, ch) in text.char_indices() {
        if ch == '_' {
            if let Some(start) = segment_start.take() {
                split_segment(text, start, offset, split_on_numerics, pieces);
            }
        } else if segment_start.is_none() {
            segment_start = Some(offset);
        }
    }
    if let Some(start) = segment_start {
        split_segment(text, start, text.len(), split_on_numerics, pieces);
    }
}

fn split_segment(
    text: &str,
    start: usize,
    end: usize,
    split_on_numerics: bool,
    pieces: &mut Vec<(usize, usize)>,
) {
    let mut chars = text[start..end].char_indices().peekable();
    let Some((_, mut prev)) = chars.next() else {
        return;
    };
    let mut piece_start = start;
    while let Some((offset, cur)) = chars.next() {
        let next = chars.peek().map(|&(_, next)| next);
        if is_boundary(prev, cur, next, split_on_numerics) {
            pieces.push((piece_start, start + offset));
            piece_start = start + offset;
        }
        prev = cur;
    }
    pieces.push((piece_start, end));
}

fn is_boundary(prev: char, cur: char, next: Option<char>, split_on_numerics: bool) -> bool {
    if split_on_numerics && prev.is_ascii_digit() != cur.is_ascii_digit() {
        return true;
    }
    if prev.is_lowercase() && cur.is_uppercase() {
        return true;
    }
    if prev.is_uppercase() && cur.is_uppercase() && next.is_some_and(char::is_lowercase) {
        return true;
    }
    false
}

fn load_token(target: &mut Token, source: &Token, position: usize, position_length: usize) {
    target.offset_from = source.offset_from;
    target.offset_to = source.offset_to;
    target.position = position;
    target.text.clone_from(&source.text);
    target.position_length = position_length;
}

impl<T: TokenStream> WordDelimiterTokenStream<T> {
    fn load_current_tail_token(&mut self) {
        let token = self.tail.token();
        let adjusted_position = token.position.saturating_add(self.position_offset);
        if !is_identifier_text(&token.text) {
            load_token(
                &mut self.current,
                token,
                adjusted_position,
                token.position_length,
            );
            return;
        }

        split_identifier(&token.text, self.split_on_numerics, &mut self.parts);
        let parts = &self.parts;
        // A single trimmed subword still differs from the original identifier.
        let is_unsplit = match self.version {
            WordDelimiterVersion::V1 => parts.len() <= 1,
            WordDelimiterVersion::V2 => {
                parts.is_empty() || (parts.len() == 1 && parts[0] == (0, token.text.len()))
            }
        };
        if is_unsplit {
            load_token(
                &mut self.current,
                token,
                adjusted_position,
                token.position_length,
            );
            return;
        }

        if self.preserve_original {
            load_token(&mut self.current, token, adjusted_position, parts.len());
        }

        for (part_idx, (start, end)) in parts.iter().copied().enumerate() {
            let mut text = self.spare_texts.pop().unwrap_or_default();
            text.clear();
            text.push_str(&token.text[start..end]);
            self.pending.push_back(Token {
                offset_from: token.offset_from + start,
                offset_to: token.offset_from + end,
                position: adjusted_position + part_idx,
                text,
                position_length: 1,
            });
        }
        self.position_offset += parts.len() - 1;
        if !self.preserve_original
            && let Some(first) = self.pending.pop_front()
        {
            self.set_current(first);
        }
    }

    fn set_current(&mut self, token: Token) {
        let previous = mem::replace(&mut self.current, token);
        self.spare_texts.push(previous.text);
    }
}

impl<T: TokenStream> TokenStream for WordDelimiterTokenStream<T> {
    fn advance(&mut self) -> bool {
        if let Some(token) = self.pending.pop_front() {
            self.set_current(token);
            return true;
        }
        if !self.tail.advance() {
            return false;
        }
        self.load_current_tail_token();
        true
    }

    fn token(&self) -> &Token {
        &self.current
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.current
    }
}

#[cfg(test)]
mod tests {
    use crate::{CodeLexTokenizer, TextAnalyzer, Token, WordDelimiterFilter, WordDelimiterVersion};
    use rstest::rstest;

    fn collect_tokens(text: &str, preserve_original: bool) -> Vec<Token> {
        let mut analyzer = TextAnalyzer::builder(CodeLexTokenizer::new(false))
            .filter(WordDelimiterFilter::new(preserve_original, true))
            .build();
        let mut stream = analyzer.token_stream(text);
        let mut tokens = Vec::new();
        stream.process(&mut |token| tokens.push(token.clone()));
        tokens
    }

    #[test]
    fn test_word_delimiter_code_identifiers() {
        let tokens = collect_tokens(
            "getUserName XMLHttpRequest parseHTML2JSON utf8_reader",
            true,
        );
        let texts = tokens
            .iter()
            .map(|token| token.text.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            texts,
            vec![
                "getUserName",
                "get",
                "User",
                "Name",
                "XMLHttpRequest",
                "XML",
                "Http",
                "Request",
                "parseHTML2JSON",
                "parse",
                "HTML",
                "2",
                "JSON",
                "utf8_reader",
                "utf",
                "8",
                "reader",
            ]
        );
    }

    #[test]
    fn test_word_delimiter_positions_span_compounds() {
        let tokens = collect_tokens("getUserName next", true);
        let positions = tokens
            .iter()
            .map(|token| (token.text.as_str(), token.position, token.position_length))
            .collect::<Vec<_>>();
        assert_eq!(
            positions,
            vec![
                ("getUserName", 0, 3),
                ("get", 0, 1),
                ("User", 1, 1),
                ("Name", 2, 1),
                ("next", 3, 1),
            ]
        );
    }

    #[rstest]
    #[case::dunder("__init__ next", "__init__", "init", 2, 6, 0)]
    #[case::leading("_id next", "_id", "id", 1, 3, 0)]
    #[case::trailing("foo_ next", "foo_", "foo", 0, 3, 0)]
    #[case::attribute("self._cache next", "_cache", "cache", 6, 11, 1)]
    #[case::unicode("_naïve_ next", "_naïve_", "naïve", 1, 7, 0)]
    #[case::cjk("_名_ next", "_名_", "名", 1, 4, 0)]
    #[case::number("_123_ next", "_123_", "123", 1, 4, 0)]
    fn test_word_delimiter_single_subword(
        #[case] text: &str,
        #[case] original: &str,
        #[case] subword: &str,
        #[case] offset_from: usize,
        #[case] offset_to: usize,
        #[case] position: usize,
        #[values(true, false)] preserve_original: bool,
    ) {
        let tokens = collect_tokens(text, preserve_original);
        let token = tokens
            .iter()
            .find(|token| token.text == subword)
            .expect("a single subword with surrounding underscores must be emitted");
        assert_eq!(token.offset_from, offset_from);
        assert_eq!(token.offset_to, offset_to);
        assert_eq!(token.position, position);
        assert_eq!(token.position_length, 1);
        assert_eq!(
            tokens.iter().any(|token| token.text == original),
            preserve_original
        );
        let next = tokens.last().unwrap();
        assert_eq!(next.text, "next");
        assert_eq!(next.position, position + 1);
        assert_eq!(tokens.len(), position + 2 + usize::from(preserve_original));
    }

    #[rstest]
    #[case::plain("init", "init")]
    #[case::placeholder("_", "_")]
    #[case::underscores("___", "___")]
    fn test_word_delimiter_unsplit_identifier(
        #[case] text: &str,
        #[case] expected: &str,
        #[values(true, false)] preserve_original: bool,
    ) {
        let tokens = collect_tokens(text, preserve_original);
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0].text, expected);
        assert_eq!(tokens[0].offset_from, 0);
        assert_eq!(tokens[0].offset_to, text.len());
        assert_eq!(tokens[0].position, 0);
        assert_eq!(tokens[0].position_length, 1);
    }

    #[rstest]
    #[case::dunder("__init__")]
    #[case::leading("_id")]
    #[case::trailing("foo_")]
    #[case::unicode("_名_")]
    fn test_legacy_word_delimiter_keeps_single_subword_unsplit(
        #[case] identifier: &str,
        #[values(true, false)] preserve_original: bool,
    ) {
        let mut analyzer = TextAnalyzer::builder(CodeLexTokenizer::new(false))
            .filter(
                WordDelimiterFilter::new(preserve_original, true)
                    .with_version(WordDelimiterVersion::V1),
            )
            .build();
        let text = format!("{identifier} next");
        let mut stream = analyzer.token_stream(&text);
        let mut tokens = Vec::new();
        stream.process(&mut |token| tokens.push(token.clone()));
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[0].text, identifier);
        assert_eq!(tokens[0].offset_from, 0);
        assert_eq!(tokens[0].offset_to, identifier.len());
        assert_eq!(tokens[0].position, 0);
        assert_eq!(tokens[0].position_length, 1);
        assert_eq!(tokens[1].text, "next");
        assert_eq!(tokens[1].position, 1);
    }
}
