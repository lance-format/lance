// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::mem;

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use crate::{Token, TokenFilter, TokenStream, Tokenizer};

/// How [`AsciiFoldingFilter`] treats a character whose compatibility
/// decomposition mixes ASCII or mapped parts with parts that have no ASCII
/// form.
///
/// The policy is part of an index's format: query text must be folded with the
/// policy its index was built with. A persisted index does not store the
/// policy; its format version selects one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AsciiFoldingPolicy {
    /// The folding of every index written before the policy existed. The
    /// non-ASCII parts of a decomposition are dropped, so `㈜` folds to `()`
    /// and `½` to `12`.
    #[default]
    Historical,
    /// Keep the non-ASCII parts of a decomposition and recompose them, so `㈜`
    /// folds to `(주)` and `½` to `1/2`.
    PreserveNonAscii,
}

/// Folds the non-ASCII characters of each token to ASCII where an ASCII form
/// exists, following an [`AsciiFoldingPolicy`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AsciiFoldingFilter {
    policy: AsciiFoldingPolicy,
}

impl AsciiFoldingFilter {
    pub fn new(policy: AsciiFoldingPolicy) -> Self {
        Self { policy }
    }

    pub fn policy(&self) -> AsciiFoldingPolicy {
        self.policy
    }
}

impl TokenFilter for AsciiFoldingFilter {
    type Tokenizer<T: Tokenizer> = AsciiFoldingFilterWrapper<T>;

    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        AsciiFoldingFilterWrapper {
            tokenizer,
            policy: self.policy,
            buffer: String::new(),
        }
    }
}

#[derive(Clone)]
pub struct AsciiFoldingFilterWrapper<T> {
    tokenizer: T,
    policy: AsciiFoldingPolicy,
    buffer: String,
}

impl<T: Tokenizer> Tokenizer for AsciiFoldingFilterWrapper<T> {
    type TokenStream<'a> = AsciiFoldingFilterTokenStream<'a, T::TokenStream<'a>>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        self.buffer.clear();
        AsciiFoldingFilterTokenStream {
            policy: self.policy,
            buffer: &mut self.buffer,
            tail: self.tokenizer.token_stream(text),
        }
    }
}

pub struct AsciiFoldingFilterTokenStream<'a, T> {
    policy: AsciiFoldingPolicy,
    buffer: &'a mut String,
    tail: T,
}

impl<T: TokenStream> TokenStream for AsciiFoldingFilterTokenStream<'_, T> {
    fn advance(&mut self) -> bool {
        if !self.tail.advance() {
            return false;
        }
        let token = self.tail.token_mut();
        if !token.text.is_ascii() {
            to_ascii(&token.text, self.policy, self.buffer);
            mem::swap(&mut token.text, self.buffer);
        }
        true
    }

    fn token(&self) -> &Token {
        self.tail.token()
    }

    fn token_mut(&mut self) -> &mut Token {
        self.tail.token_mut()
    }
}

fn to_ascii(text: &str, policy: AsciiFoldingPolicy, output: &mut String) {
    output.clear();
    output.reserve(text.len());
    for ch in text.chars() {
        if ch.is_ascii() {
            output.push(ch);
            continue;
        }

        if let Some(mapped) = fold_char(ch, policy) {
            output.push_str(mapped);
            continue;
        }

        fold_decomposition(ch, policy, output);
    }
}

/// Fold one non-ASCII character through its compatibility decomposition.
///
/// The ASCII parts of the decomposition are kept, combining marks are dropped
/// and known letters are mapped by [`fold_char`]. The historical policy drops
/// every other part; [`AsciiFoldingPolicy::PreserveNonAscii`] keeps them and
/// recomposes the result, so that `㈜` becomes `(주)` and not `()`. A
/// character whose decomposition has no ASCII or mapped part at all, such as
/// a Hangul syllable or a CJK ideograph, is left as it is by both policies.
fn fold_decomposition(ch: char, policy: AsciiFoldingPolicy, output: &mut String) {
    let preserve = policy == AsciiFoldingPolicy::PreserveNonAscii;
    let mut folded = String::new();
    let mut has_ascii = false;
    for decomposed in ch.nfkd() {
        if decomposed.is_ascii() {
            folded.push(decomposed);
            has_ascii = true;
        } else if is_combining_mark(decomposed) {
            continue;
        } else if let Some(mapped) = fold_char(decomposed, policy) {
            folded.push_str(mapped);
            has_ascii = true;
        } else if preserve {
            folded.push(decomposed);
        }
    }

    if !has_ascii {
        output.push(ch);
    } else if preserve {
        output.extend(folded.nfc());
    } else {
        output.push_str(&folded);
    }
}

fn fold_char(ch: char, policy: AsciiFoldingPolicy) -> Option<&'static str> {
    match ch {
        'ß' => Some("ss"),
        'ẞ' => Some("SS"),
        'Æ' => Some("AE"),
        'æ' => Some("ae"),
        'Œ' => Some("OE"),
        'œ' => Some("oe"),
        'Ø' => Some("O"),
        'ø' => Some("o"),
        'Ł' => Some("L"),
        'ł' => Some("l"),
        'Đ' | 'Ð' => Some("D"),
        'đ' | 'ð' => Some("d"),
        'Þ' => Some("TH"),
        'þ' => Some("th"),
        'Ħ' => Some("H"),
        'ħ' => Some("h"),
        'Ŧ' => Some("T"),
        'ŧ' => Some("t"),
        'Ŋ' => Some("N"),
        'ŋ' => Some("n"),
        'ı' => Some("i"),
        'ĸ' => Some("k"),
        'ſ' => Some("s"),
        // FRACTION SLASH, from the decomposition of vulgar fractions such as ½.
        '⁄' if policy == AsciiFoldingPolicy::PreserveNonAscii => Some("/"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::{AsciiFoldingFilter, AsciiFoldingPolicy, RawTokenizer, TextAnalyzer, Token};

    fn collect_tokens_with(policy: AsciiFoldingPolicy, text: &str) -> Vec<Token> {
        let mut analyzer = TextAnalyzer::builder(RawTokenizer::default())
            .filter(AsciiFoldingFilter::new(policy))
            .build();
        let mut stream = analyzer.token_stream(text);
        let mut tokens = Vec::new();
        stream.process(&mut |token| tokens.push(token.clone()));
        tokens
    }

    fn collect_tokens(text: &str) -> Vec<Token> {
        collect_tokens_with(AsciiFoldingPolicy::Historical, text)
    }

    fn fold(policy: AsciiFoldingPolicy, text: &str) -> String {
        collect_tokens_with(policy, text)[0].text.clone()
    }

    const BOTH: [AsciiFoldingPolicy; 2] = [
        AsciiFoldingPolicy::Historical,
        AsciiFoldingPolicy::PreserveNonAscii,
    ];

    #[test]
    fn test_ascii_folding_accents() {
        for policy in BOTH {
            assert_eq!(fold(policy, "café"), "cafe");
        }
    }

    #[test]
    fn test_ascii_folding_sharp_s() {
        for policy in BOTH {
            assert_eq!(fold(policy, "straße"), "strasse");
        }
    }

    #[test]
    fn test_ascii_folding_cjk_unchanged() {
        for policy in BOTH {
            assert_eq!(fold(policy, "こんにちは世界"), "こんにちは世界");
        }
    }

    #[test]
    fn test_default_policy_is_historical() {
        assert_eq!(
            AsciiFoldingFilter::default().policy(),
            AsciiFoldingPolicy::Historical
        );
    }

    /// The historical policy must keep producing the tokens every index
    /// written before the policy existed holds.
    #[test]
    fn test_historical_policy_keeps_the_old_tokens() {
        let tokens = collect_tokens("㈜한국전력");
        assert_eq!(tokens[0].text, "()한국전력");
        assert_eq!(collect_tokens("½")[0].text, "12");
        assert_eq!(collect_tokens("¼분기")[0].text, "14분기");
        assert_eq!(collect_tokens("⁄")[0].text, "⁄");
    }

    #[test]
    fn test_preserving_policy_keeps_the_text_of_parenthesized_hangul() {
        // Company and association marks used in Korean names: (주) and (사).
        let preserve = AsciiFoldingPolicy::PreserveNonAscii;
        assert_eq!(fold(preserve, "㈜한국전력"), "(주)한국전력");
        assert_eq!(fold(preserve, "㈔한국정보화진흥원"), "(사)한국정보화진흥원");
    }

    #[test]
    fn test_preserving_policy_vulgar_fractions() {
        // ½ used to fold to "12", the same token as the number twelve.
        let preserve = AsciiFoldingPolicy::PreserveNonAscii;
        assert_eq!(fold(preserve, "½"), "1/2");
        assert_eq!(fold(preserve, "¼분기"), "1/4분기");
        assert_eq!(fold(preserve, "⁄"), "/");
    }

    #[test]
    fn test_ascii_folding_hangul_and_fullwidth() {
        for policy in BOTH {
            assert_eq!(fold(policy, "한국어"), "한국어");
            assert_eq!(fold(policy, "㉠"), "㉠");
            assert_eq!(fold(policy, "ＡＢＣ①"), "ABC1");
            assert_eq!(fold(policy, "ﾊﾝｶｸ"), "ﾊﾝｶｸ");
        }
    }
}
