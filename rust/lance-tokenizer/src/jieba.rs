// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use crate::{TextAnalyzer, TextAnalyzerBuilder, Token, TokenStream, Tokenizer};

/// Shares one dictionary between clones: the index hands every query its own tokenizer
/// clone, and copying the whole dictionary (about 350k words) cost each query and each
/// opened segment hundreds of milliseconds.
#[derive(Clone)]
pub struct JiebaTokenizer {
    jieba: Arc<jieba_rs::Jieba>,
}

impl JiebaTokenizer {
    pub fn new(jieba: jieba_rs::Jieba) -> Self {
        Self {
            jieba: Arc::new(jieba),
        }
    }

    /// Convert to a tokenizer that copies every token into one reused buffer.
    ///
    /// jieba already reports byte offsets, so the streaming tokenizer needs
    /// neither a per-document char table nor a `String` per token. Its streams
    /// borrow their input; the original tokenizer continues to produce owned
    /// streams.
    ///
    /// ```
    /// use lance_tokenizer::{JiebaTokenizer, TokenStream, Tokenizer};
    ///
    /// let mut jieba = jieba_rs::Jieba::empty();
    /// jieba.add_word("蓝天", Some(10), None);
    /// let mut tokenizer = JiebaTokenizer::new(jieba).into_streaming();
    /// let mut stream = tokenizer.token_stream("蓝天");
    /// assert!(stream.advance());
    /// assert_eq!(stream.token().text, "蓝天");
    /// ```
    pub fn into_streaming(self) -> JiebaStreamingTokenizer {
        JiebaStreamingTokenizer {
            inner: self,
            token: Token::default(),
        }
    }

    pub fn analyzer(self) -> TextAnalyzer {
        TextAnalyzer::builder(self).build()
    }

    pub fn analyzer_builder(self) -> TextAnalyzerBuilder {
        TextAnalyzer::builder(self).dynamic()
    }

    fn tokenize<'a>(&self, text: &'a str) -> std::vec::IntoIter<jieba_rs::Token<'a>> {
        self.jieba
            .tokenize(text, jieba_rs::TokenizeMode::Search, true)
            .into_iter()
    }
}

pub struct JiebaTokenStream {
    tokens: Vec<Token>,
    index: usize,
}

impl TokenStream for JiebaTokenStream {
    fn advance(&mut self) -> bool {
        if self.index < self.tokens.len() {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn token(&self) -> &Token {
        &self.tokens[self.index - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.tokens[self.index - 1]
    }
}

impl Tokenizer for JiebaTokenizer {
    type TokenStream<'a> = JiebaTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let tokens = self
            .tokenize(text)
            .map(|token| Token {
                offset_from: token.byte_start,
                offset_to: token.byte_end,
                position: token.start,
                text: token.word.to_owned(),
                position_length: token.end - token.start,
            })
            .collect();
        JiebaTokenStream { tokens, index: 0 }
    }
}

/// Jieba segmentation that copies every token into one reused buffer.
///
/// Construct this tokenizer with [`JiebaTokenizer::into_streaming`].
#[derive(Clone)]
pub struct JiebaStreamingTokenizer {
    inner: JiebaTokenizer,
    token: Token,
}

impl JiebaStreamingTokenizer {
    pub fn analyzer(self) -> TextAnalyzer {
        TextAnalyzer::builder(self).build()
    }

    pub fn analyzer_builder(self) -> TextAnalyzerBuilder {
        TextAnalyzer::builder(self).dynamic()
    }
}

/// Borrowed token stream produced by [`JiebaStreamingTokenizer`].
pub struct JiebaStreamingTokenStream<'a> {
    tokens: std::vec::IntoIter<jieba_rs::Token<'a>>,
    token: &'a mut Token,
}

impl TokenStream for JiebaStreamingTokenStream<'_> {
    fn advance(&mut self) -> bool {
        let Some(token) = self.tokens.next() else {
            return false;
        };
        // Rewrite every field: filters may have mutated the reused token.
        self.token.offset_from = token.byte_start;
        self.token.offset_to = token.byte_end;
        self.token.position = token.start;
        self.token.position_length = token.end - token.start;
        self.token.text.clear();
        self.token.text.push_str(token.word);
        true
    }

    fn token(&self) -> &Token {
        self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        self.token
    }
}

impl Tokenizer for JiebaStreamingTokenizer {
    type TokenStream<'a> = JiebaStreamingTokenStream<'a>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        JiebaStreamingTokenStream {
            tokens: self.inner.tokenize(text),
            token: &mut self.token,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jieba() -> jieba_rs::Jieba {
        let mut jieba = jieba_rs::Jieba::empty();
        jieba.add_word("蓝天", Some(10), None);
        jieba.add_word("白云", Some(10), None);
        jieba.add_word("中国", Some(10), None);
        jieba.add_word("科学", Some(10), None);
        jieba.add_word("科学院", Some(10), None);
        jieba.add_word("中国科学院", Some(100), None);
        jieba
    }

    fn tokenizer() -> JiebaTokenizer {
        JiebaTokenizer::new(jieba())
    }

    fn collect<T: Tokenizer>(tokenizer: &mut T, text: &str) -> Vec<Token> {
        let mut stream = tokenizer.token_stream(text);
        let mut tokens = Vec::new();
        stream.process(&mut |token| tokens.push(token.clone()));
        tokens
    }

    /// The char-index table `token_stream` used before jieba's byte offsets were reused.
    fn expected_from_char_indices(text: &str) -> Vec<Token> {
        let mut indices = text.char_indices().collect::<Vec<_>>();
        indices.push((text.len(), '\0'));
        jieba()
            .tokenize(text, jieba_rs::TokenizeMode::Search, true)
            .into_iter()
            .map(|token| Token {
                offset_from: indices[token.start].0,
                offset_to: indices[token.end].0,
                position: token.start,
                text: text[indices[token.start].0..indices[token.end].0].to_owned(),
                position_length: token.end - token.start,
            })
            .collect()
    }

    #[test]
    fn test_clones_share_the_dictionary() {
        let tokenizer = tokenizer();
        let clone = tokenizer.clone();
        assert!(Arc::ptr_eq(&tokenizer.jieba, &clone.jieba));

        let mut clone = clone;
        assert_eq!(
            collect(&mut clone, "蓝天白云")
                .iter()
                .map(|token| token.text.as_str())
                .collect::<Vec<_>>(),
            ["蓝天", "白云"]
        );
    }

    #[test]
    fn test_streaming_clones_share_the_dictionary_with_independent_buffers() {
        let mut first = tokenizer().into_streaming();
        let mut second = first.clone();
        assert!(Arc::ptr_eq(&first.inner.jieba, &second.inner.jieba));

        let mut first_stream = first.token_stream("蓝天白云");
        let mut second_stream = second.token_stream("蓝天白云");
        assert!(first_stream.advance());
        assert!(second_stream.advance());
        first_stream.token_mut().text.push_str("mutated");
        assert_eq!(second_stream.token().text, "蓝天");
    }

    #[test]
    fn test_jieba_owned_stream_outlives_input() {
        let mut stream = {
            let text = String::from("蓝天白云");
            let mut tokenizer = tokenizer();
            tokenizer.token_stream(&text)
        };
        assert!(stream.advance());
        assert_eq!(stream.token().text, "蓝天");
        assert!(stream.advance());
        assert_eq!(stream.token().text, "白云");
        assert!(!stream.advance());
    }

    #[rstest::rstest]
    #[case::mixed("蓝天 white cloud 白云")]
    #[case::search_subwords("中国科学院的蓝天白云")]
    #[case::punctuation("你好，世界！测试 100%")]
    #[case::whitespace("  蓝天 \t\n 白云  ")]
    #[case::crlf("蓝天\r\n白云\r\n")]
    #[case::emoji("蓝天🙂白云🚀")]
    #[case::long_word(&"长".repeat(300))]
    #[case::empty("")]
    #[case::full_width("ＡＢＣ　蓝天")]
    fn test_streaming_jieba_matches_owned(#[case] text: &str) {
        let owned = collect(&mut tokenizer(), text);
        let streaming = collect(&mut tokenizer().into_streaming(), text);
        assert_eq!(streaming, owned);
        // Byte offsets, not char indices: slicing the input must reproduce the token text.
        for token in &streaming {
            assert_eq!(
                text.get(token.offset_from..token.offset_to),
                Some(token.text.as_str())
            );
        }
    }

    #[rstest::rstest]
    #[case::chinese("蓝天白云")]
    #[case::search_subwords("中国科学院的蓝天白云")]
    #[case::mixed("蓝天 emoji🙂 白云")]
    #[case::empty("")]
    fn test_jieba_offsets_match_char_indices(#[case] text: &str) {
        let expected = expected_from_char_indices(text);
        let owned = collect(&mut tokenizer(), text);
        let streaming = collect(&mut tokenizer().into_streaming(), text);
        assert_eq!(owned, expected);
        assert_eq!(streaming, expected);
        if text.contains("中国科学院") {
            let texts: Vec<&str> = streaming.iter().map(|t| t.text.as_str()).collect();
            for expected_subword in ["中国", "科学", "科学院", "中国科学院"] {
                assert!(
                    texts.contains(&expected_subword),
                    "expected Search mode subword {expected_subword:?} in {texts:?}"
                );
            }
        }
    }

    #[test]
    fn test_streaming_jieba_resets_mutated_token_fields() {
        let mut tokenizer = tokenizer().into_streaming();
        let mut stream = tokenizer.token_stream("蓝天白云");
        assert!(stream.advance());
        assert_eq!(stream.token().text, "蓝天");
        let token = stream.token_mut();
        token.text.push_str("changed");
        token.position = 99;
        token.position_length = 7;
        token.offset_to = 999;
        assert!(stream.advance());
        assert_eq!(
            stream.token(),
            &Token {
                text: "白云".to_owned(),
                offset_from: 6,
                offset_to: 12,
                position: 2,
                position_length: 2,
            }
        );
        assert!(!stream.advance());
        assert!(!stream.advance());
    }
}
