// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::VecDeque;
use std::mem;

use icu_properties::CodePointMapData;
use icu_properties::props::{GeneralCategory, GeneralCategoryGroup};

use crate::word_marks::is_mark;
use crate::{Token, TokenFilter, TokenStream, Tokenizer};

/// Splits code identifiers into subword tokens.
///
/// Leading and trailing underscores are removed from subwords. The original
/// identifier can be preserved at the first subword position. Tokens containing
/// only underscores pass through unchanged. Plural acronyms such as `URLs`
/// emit `URLs` and `URL` at the same position.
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
}

impl WordDelimiterFilter {
    pub fn new(preserve_original: bool, split_on_numerics: bool) -> Self {
        Self {
            preserve_original,
            split_on_numerics,
        }
    }
}

impl TokenFilter for WordDelimiterFilter {
    type Tokenizer<T: Tokenizer> = WordDelimiterFilterWrapper<T>;

    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        WordDelimiterFilterWrapper {
            tokenizer,
            preserve_original: self.preserve_original,
            split_on_numerics: self.split_on_numerics,
        }
    }
}

#[derive(Clone)]
/// Tokenizer wrapper produced by [`WordDelimiterFilter`].
pub struct WordDelimiterFilterWrapper<T> {
    tokenizer: T,
    preserve_original: bool,
    split_on_numerics: bool,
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
    position_offset: usize,
    parts: Vec<(usize, usize)>,
    spare_texts: Vec<String>,
}

fn is_identifier_text(text: &str) -> bool {
    text.chars().any(|ch| ch == '_' || ch.is_alphanumeric())
}

fn split_identifier(text: &str, split_on_numerics: bool, pieces: &mut Vec<(usize, usize)>) {
    pieces.clear();
    let mut previous: Option<IdentifierChar> = None;
    let mut start = 0;
    let mut chars = text.char_indices();
    while let Some((offset, ch)) = chars.next() {
        if ch == '_' {
            if previous.take().is_some() {
                pieces.push((start, offset));
            }
            continue;
        }
        // A mark belongs to its base character and has no case or digit boundary of its own.
        if is_mark(ch) {
            continue;
        }
        let current = IdentifierChar::from(ch);
        match previous.replace(current) {
            None => start = offset,
            Some(prev) if prev.is_boundary_before(current, chars.as_str(), split_on_numerics) => {
                pieces.push((start, offset));
                start = offset;
            }
            _ => {}
        }
    }
    if previous.is_some() {
        pieces.push((start, text.len()));
    }
}

#[derive(Clone, Copy)]
enum IdentifierChar {
    Cased(char),
    Uncased,
    Number,
    Other,
}

impl From<char> for IdentifierChar {
    fn from(ch: char) -> Self {
        if ch.is_ascii_alphabetic() {
            return Self::Cased(ch);
        }
        let category = CodePointMapData::<GeneralCategory>::new().get(ch);
        if GeneralCategoryGroup::Number.contains(category) {
            Self::Number
        } else if GeneralCategoryGroup::CasedLetter.contains(category)
            || ch.is_lowercase()
            || ch.is_uppercase()
        {
            // Some modifier letters, such as ʰ, also have the Unicode Lowercase property.
            Self::Cased(ch)
        } else if GeneralCategoryGroup::Letter.contains(category) {
            Self::Uncased
        } else {
            Self::Other
        }
    }
}

impl IdentifierChar {
    fn is_boundary_before(self, next: Self, rest: &str, split_on_numerics: bool) -> bool {
        match (self, next) {
            (Self::Number, Self::Number) => false,
            (Self::Number, _) | (_, Self::Number) => split_on_numerics,
            (Self::Cased(_), Self::Uncased) | (Self::Uncased, Self::Cased(_)) => true,
            (Self::Cased(prev), Self::Cased(cur)) => is_case_boundary(prev, cur, rest),
            _ => false,
        }
    }
}

fn is_case_boundary(prev: char, cur: char, rest: &str) -> bool {
    if prev.is_lowercase() && cur.is_uppercase() {
        return true;
    }
    if !prev.is_uppercase() || !cur.is_uppercase() {
        return false;
    }
    let mut following = rest
        .chars()
        .take_while(|ch| *ch != '_')
        .filter(|ch| !is_mark(*ch));
    let next = following.next();
    if prev.is_ascii_uppercase() && cur.is_ascii_uppercase() {
        // The last capital starts a word in XMLAssert and belongs to the acronym in URLs or IPv6.
        let is_suffix = match next {
            Some('s') => following.next().is_none_or(|ch| {
                ch.is_uppercase()
                    || matches!(
                        IdentifierChar::from(ch),
                        IdentifierChar::Number | IdentifierChar::Uncased
                    )
            }),
            Some('v') => following
                .next()
                .is_some_and(|ch| matches!(IdentifierChar::from(ch), IdentifierChar::Number)),
            _ => false,
        };
        if is_suffix {
            return false;
        }
    }
    next.is_some_and(char::is_lowercase)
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
        // A single subword can still be shorter than the identifier (e.g. `__init__`).
        if parts.is_empty() || (parts.len() == 1 && parts[0] == (0, token.text.len())) {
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
        } else if self.tail.advance() {
            self.load_current_tail_token();
        } else {
            return false;
        }

        let token = &self.current;
        if let Some(singular) = token.text.strip_suffix('s')
            && singular.len() >= 2
            && singular.bytes().all(|byte| byte.is_ascii_uppercase())
        {
            let mut text = self.spare_texts.pop().unwrap_or_default();
            text.clear();
            text.push_str(singular);
            self.pending.push_front(Token {
                offset_from: token.offset_from,
                offset_to: token.offset_from + singular.len(),
                position: token.position,
                position_length: token.position_length,
                text,
            });
        }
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
    use crate::{CodeLexTokenizer, TextAnalyzer, Token, WordDelimiterFilter};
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

    #[rstest]
    #[case::camel("cafe\u{301}Reader", &["cafe\u{301}", "Reader"])]
    #[case::acronym("HTTPA\u{308}pfel", &["HTTP", "A\u{308}pfel"])]
    #[case::number("v2\u{20e3}Alpha", &["v", "2\u{20e3}", "Alpha"])]
    #[case::devanagari("नमस्ते_नाम", &["नमस्ते", "नाम"])]
    #[case::cased_and_caseless("get日本語Variable", &["get", "日本語", "Variable"])]
    #[case::combining_mark_at_boundary("भाषाKey", &["भाषा", "Key"])]
    #[case::caseless_run("日本語ユーザー", &["日本語ユーザー"])]
    #[case::titlecase("aǅb字", &["aǅb", "字"])]
    #[case::lowercase_modifier("xʰ名", &["xʰ", "名"])]
    #[case::arabic_indic_digits("var١٢٣Name", &["var", "١٢٣", "Name"])]
    #[case::superscript("x²", &["x", "²"])]
    #[case::fullwidth("ｕｔｆ８", &["ｕｔｆ", "８"])]
    fn test_unicode_identifier_subwords(#[case] input: &str, #[case] expected: &[&str]) {
        let tokens = collect_tokens(input, false);
        assert_eq!(
            tokens.iter().map(|t| t.text.as_str()).collect::<Vec<_>>(),
            expected
        );
        for (position, token) in tokens.iter().enumerate() {
            assert_eq!(token.position, position);
            assert_eq!(&input[token.offset_from..token.offset_to], token.text);
        }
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
    #[case::standalone("URLs", &["URLs", "URL"])]
    #[case::camel("userIDs", &["user", "IDs", "ID"])]
    #[case::before_word("getAPIsList", &["get", "APIs", "API", "List"])]
    #[case::underscore_and_digit("PDFs_UUIDs2", &["PDFs", "PDF", "UUIDs", "UUID", "2"])]
    #[case::adjacent_acronyms("IDsAPIs", &["IDs", "ID", "APIs", "API"])]
    #[case::version("IPv6Address", &["IPv", "6", "Address"])]
    #[case::fullwidth_version("IPv６Address", &["IPv", "６", "Address"])]
    #[case::plural_before_number("IDs٤", &["IDs", "ID", "٤"])]
    #[case::plural_before_caseless("URLs名称", &["URLs", "URL", "名称"])]
    #[case::capitalized_word("XMLAssert", &["XML", "Assert"])]
    #[case::ordinary_plural("Users", &["Users"])]
    fn test_acronym_subwords(#[case] input: &str, #[case] expected: &[&str]) {
        let tokens = collect_tokens(input, false);
        let texts: Vec<_> = tokens.iter().map(|token| token.text.as_str()).collect();
        assert_eq!(texts, expected);
    }

    #[test]
    fn test_acronym_suffix_with_numeric_splitting_disabled() {
        let mut analyzer = TextAnalyzer::builder(CodeLexTokenizer::new(false))
            .filter(WordDelimiterFilter::new(false, false))
            .build();
        let mut stream = analyzer.token_stream("IDs2 IPv6 IDs４ IPv６ x² go名３段End");
        let mut texts = Vec::new();
        stream.process(&mut |token| texts.push(token.text.clone()));
        assert_eq!(
            texts,
            [
                "IDs2",
                "IPv6",
                "IDs４",
                "IPv６",
                "x²",
                "go",
                "名３段",
                "End"
            ]
        );
    }

    #[rstest]
    fn test_acronym_plural_positions_and_offsets(#[values(true, false)] preserve_original: bool) {
        let tokens = collect_tokens("getAPIsList next", preserve_original);
        let actual: Vec<_> = tokens
            .iter()
            .map(|token| {
                (
                    token.text.as_str(),
                    token.position,
                    token.position_length,
                    token.offset_from,
                    token.offset_to,
                )
            })
            .collect();
        let mut expected = Vec::new();
        if preserve_original {
            expected.push(("getAPIsList", 0, 3, 0, 11));
        }
        expected.extend([
            ("get", 0, 1, 0, 3),
            ("APIs", 1, 1, 3, 7),
            ("API", 1, 1, 3, 6),
            ("List", 2, 1, 7, 11),
            ("next", 3, 1, 12, 16),
        ]);
        assert_eq!(actual, expected);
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
}
