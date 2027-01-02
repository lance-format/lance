// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_schema::{DataType, Field};
use lance_arrow::json::JsonEncoding;
use lance_core::Error;
use lance_tokenizer::{BoxTokenStream, TextAnalyzer, Token, TokenStream};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::str::FromStr;

/// Document type for full text search.
#[derive(Debug, Clone)]
pub enum DocType {
    Text,
    Json,
}

/// Controls how JSON documents are represented inside the inverted index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonTokenizerMode {
    /// Emit one token stream for each source JSON document.
    SingleDocument,
    /// Flatten arrays into multiple sub-doc token streams for each source JSON document.
    FlattenedSubDocs,
}

impl AsRef<str> for JsonTokenizerMode {
    fn as_ref(&self) -> &str {
        match self {
            Self::SingleDocument => "single_document",
            Self::FlattenedSubDocs => "flattened_sub_docs",
        }
    }
}

impl FromStr for JsonTokenizerMode {
    type Err = Error;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "single_document" => Ok(Self::SingleDocument),
            "flattened_sub_docs" => Ok(Self::FlattenedSubDocs),
            _ => Err(Error::invalid_input(format!(
                "unknown JSON tokenizer mode {value:?}; expected 'single_document' or 'flattened_sub_docs'"
            ))),
        }
    }
}

impl AsRef<str> for DocType {
    fn as_ref(&self) -> &str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
        }
    }
}

impl TryFrom<&Field> for DocType {
    type Error = lance_core::Error;

    fn try_from(field: &Field) -> Result<Self, Self::Error> {
        // JSON text is also `Utf8`, so it must be recognized before plain text.
        if JsonEncoding::of_field(field).is_some() {
            return Ok(Self::Json);
        }
        match field.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(Self::Text),
            DataType::List(field) | DataType::LargeList(field)
                if matches!(
                    field.data_type(),
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) =>
            {
                Ok(Self::Text)
            }
            _ => Err(lance_core::Error::invalid_input_source(
                format!("field {} is not json", field.name()).into(),
            )),
        }
    }
}

impl DocType {
    /// Get the length of the prefix before value.
    ///  - JSON Token: path,type,value
    ///  - Text Token: value
    pub fn prefix_len(&self, token: &str) -> usize {
        match self {
            Self::Json => {
                if let Some(pos) = token.find(',')
                    && let Some(second_pos) = token[pos + 1..].find(',')
                {
                    return pos + second_pos + 2;
                }
                panic!("json token must be in format of <path>,<type>,<value>")
            }
            Self::Text => 0,
        }
    }
}

/// Lance full text search tokenizer.
///
/// Search text and indexed documents can require different tokenization. For JSON:
/// 1. Legacy query text uses `path,type,value` triplets separated by `;`.
///    [`MatchQuery::with_json_path`](crate::scalar::inverted::query::MatchQuery::with_json_path)
///    and [`PhraseQuery::with_json_path`](crate::scalar::inverted::query::PhraseQuery::with_json_path)
///    keep literal string queries separate from their JSON paths.
/// 2. Document text is a json string.
pub trait LanceTokenizer: Send + Sync + std::fmt::Debug {
    /// Tokenize query text for search.
    fn token_stream_for_search<'a>(&'a mut self, query_text: &'a str) -> BoxTokenStream<'a>;
    /// Tokenize document text for index.
    fn token_stream_for_doc<'a>(&'a mut self, text: &'a str) -> BoxTokenStream<'a>;
    /// Visit each token of a document without allocating a boxed token stream.
    /// Return `false` from `f` to stop iteration early.
    fn for_each_doc_token(&mut self, text: &str, f: &mut dyn FnMut(&Token) -> bool) {
        let mut stream = self.token_stream_for_doc(text);
        while stream.advance() {
            if !f(stream.token()) {
                break;
            }
        }
    }
    /// Tokenize document text into one or more internal inverted-index documents.
    fn token_streams_for_doc(&mut self, text: &str) -> lance_core::Result<Vec<Vec<Token>>> {
        let mut stream = self.token_stream_for_doc(text);
        let mut tokens = Vec::new();
        while let Some(token) = stream.try_next().map_err(Error::invalid_input)? {
            tokens.push(token.clone());
        }
        Ok(vec![tokens])
    }
    /// Clone the tokenizer.
    fn box_clone(&self) -> Box<dyn LanceTokenizer>;
    /// Return a tokenizer when explicit fuzzy queries require a different syntax.
    /// Text reuses the configured analyzer. JSON restricts queries to triplets.
    ///
    /// ```
    /// use lance_index::scalar::InvertedIndexParams;
    ///
    /// let tokenizer = InvertedIndexParams::code().split_identifiers(true).build()?;
    /// assert!(tokenizer.explicit_fuzzy_query_tokenizer().is_none());
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn explicit_fuzzy_query_tokenizer(&self) -> Option<Box<dyn LanceTokenizer>> {
        None
    }
    /// Get document type.
    fn doc_type(&self) -> DocType;
    /// Get the JSON tokenization mode, if this tokenizer handles JSON documents.
    fn json_tokenizer_mode(&self) -> Option<JsonTokenizerMode> {
        None
    }

    /// Whether tokens sharing a position are aliases for BM25 document length.
    ///
    /// Split code identifiers retain the original without adding another word
    /// at the first subword's position. Other tokenizers keep token-count norms.
    ///
    /// # Examples
    ///
    /// ```
    /// use lance_index::scalar::InvertedIndexParams;
    ///
    /// let tokenizer = InvertedIndexParams::code().split_identifiers(true).build()?;
    /// assert!(tokenizer.discount_overlaps());
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn discount_overlaps(&self) -> bool {
        false
    }

    /// Whether query tokens form independent term groups regardless of position.
    ///
    /// Ngrams emit a placeholder position of zero, which does not indicate
    /// alternatives. Query collection gives each of these tokens its own group;
    /// other tokenizers retain genuine same-position alternatives.
    ///
    /// # Examples
    ///
    /// ```
    /// use lance_index::scalar::InvertedIndexParams;
    ///
    /// let tokenizer = InvertedIndexParams::default().base_tokenizer("ngram".into()).build()?;
    /// assert!(tokenizer.query_tokens_are_independent());
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn query_tokens_are_independent(&self) -> bool {
        false
    }
}

impl Clone for Box<dyn LanceTokenizer> {
    fn clone(&self) -> Self {
        self.box_clone()
    }
}

#[derive(Clone)]
pub struct TextTokenizer {
    tokenizer: TextAnalyzer,
    pub(super) discount_overlaps: bool,
    pub(super) has_independent_query_tokens: bool,
}

impl std::fmt::Debug for TextTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TextTokenizer")
    }
}

impl TextTokenizer {
    pub fn new(tokenizer: TextAnalyzer) -> Self {
        Self {
            tokenizer,
            discount_overlaps: false,
            has_independent_query_tokens: false,
        }
    }
}

impl LanceTokenizer for TextTokenizer {
    fn token_stream_for_search<'a>(&'a mut self, query_text: &'a str) -> BoxTokenStream<'a> {
        self.tokenizer.token_stream(query_text)
    }

    fn token_stream_for_doc<'a>(&'a mut self, text: &'a str) -> BoxTokenStream<'a> {
        self.tokenizer.token_stream(text)
    }

    fn for_each_doc_token(&mut self, text: &str, f: &mut dyn FnMut(&Token) -> bool) {
        self.tokenizer.for_each_token(text, f);
    }

    fn box_clone(&self) -> Box<dyn LanceTokenizer> {
        Box::new(self.clone())
    }

    fn doc_type(&self) -> DocType {
        DocType::Text
    }

    fn discount_overlaps(&self) -> bool {
        self.discount_overlaps
    }

    fn query_tokens_are_independent(&self) -> bool {
        self.has_independent_query_tokens
    }
}

#[derive(Clone)]
pub struct JsonTokenizer {
    tokenizer: TextAnalyzer,
    mode: JsonTokenizerMode,
    disable_cross_array_unnest: bool,
    is_legacy_query_syntax: bool,
}

impl JsonTokenizer {
    pub fn new(tokenizer: TextAnalyzer) -> Self {
        Self {
            tokenizer,
            mode: JsonTokenizerMode::SingleDocument,
            disable_cross_array_unnest: false,
            is_legacy_query_syntax: false,
        }
    }

    /// Restrict search queries to the legacy triplet syntax.
    ///
    /// Explicit fuzzy search uses this mode because its value-prefix handling
    /// cannot safely expand terms for arbitrary JSON paths.
    ///
    /// ```
    /// use lance_index::scalar::inverted::tokenizer::document_tokenizer::JsonTokenizer;
    /// use lance_tokenizer::{SimpleTokenizer, TextAnalyzer};
    ///
    /// let analyzer = TextAnalyzer::builder(SimpleTokenizer::default()).build();
    /// let tokenizer = JsonTokenizer::new(analyzer).with_legacy_query_syntax();
    /// ```
    pub fn with_legacy_query_syntax(mut self) -> Self {
        self.is_legacy_query_syntax = true;
        self
    }

    #[doc(hidden)]
    pub fn with_mode(mut self, mode: JsonTokenizerMode) -> Self {
        self.mode = mode;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_disable_cross_array_unnest(
        mut self,
        disable_cross_array_unnest: bool,
    ) -> Self {
        self.disable_cross_array_unnest = disable_cross_array_unnest;
        self
    }
}

impl std::fmt::Debug for JsonTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsonTokenizer")
            .field("mode", &self.mode)
            .field(
                "disable_cross_array_unnest",
                &self.disable_cross_array_unnest,
            )
            .finish()
    }
}

impl LanceTokenizer for JsonTokenizer {
    fn token_stream_for_search<'a>(&'a mut self, query_text: &'a str) -> BoxTokenStream<'a> {
        if self.is_legacy_query_syntax && query_text.starts_with(JSON_QUERY_PREFIX) {
            return BoxTokenStream::new(OwnedTokenStream::new(Vec::new()))
                .with_error("json_path requires fuzziness=0 and prefix_length=0");
        }
        match flatten_triplet(query_text, self.mode, &mut self.tokenizer) {
            Ok(tokens) => BoxTokenStream::new(OwnedTokenStream::new(tokens)),
            Err(error) => BoxTokenStream::new(OwnedTokenStream::new(Vec::new())).with_error(error),
        }
    }

    fn token_stream_for_doc<'a>(&'a mut self, text: &'a str) -> BoxTokenStream<'a> {
        if self.mode == JsonTokenizerMode::FlattenedSubDocs {
            return BoxTokenStream::new(OwnedTokenStream::new(Vec::new())).with_error(
                "flattened_sub_docs mode requires token_streams_for_doc; \
                 token_stream_for_doc only supports single_document mode",
            );
        }
        match self.token_streams_for_doc(text) {
            Ok(documents) => BoxTokenStream::new(OwnedTokenStream::new(
                documents.into_iter().next().unwrap_or_default(),
            )),
            Err(error) => {
                BoxTokenStream::new(OwnedTokenStream::new(Vec::new())).with_error(error.to_string())
            }
        }
    }

    fn token_streams_for_doc(&mut self, text: &str) -> lance_core::Result<Vec<Vec<Token>>> {
        // A NULL JSON value reaches the tokenizer as empty text, as a NULL text
        // value does. Like an empty object, it has no tokens.
        let value: Value = if text.is_empty() {
            Value::Object(Default::default())
        } else {
            serde_json::from_slice(text.as_bytes()).map_err(|err| {
                Error::invalid_input(format!(
                    "failed to parse JSON document for FTS indexing: {err}"
                ))
            })?
        };

        match self.mode {
            JsonTokenizerMode::SingleDocument => {
                let mut tokens = Vec::new();
                let mut position = 0;
                flatten_json(&value, "", &mut tokens, &mut position, &mut self.tokenizer);
                Ok(vec![tokens])
            }
            JsonTokenizerMode::FlattenedSubDocs => Ok(JsonFlattener {
                tokenizer: &mut self.tokenizer,
                disable_cross_array_unnest: self.disable_cross_array_unnest,
            }
            .tokenize(&value)),
        }
    }

    fn box_clone(&self) -> Box<dyn LanceTokenizer> {
        Box::new(self.clone())
    }

    fn doc_type(&self) -> DocType {
        DocType::Json
    }

    fn explicit_fuzzy_query_tokenizer(&self) -> Option<Box<dyn LanceTokenizer>> {
        Some(Box::new(self.clone().with_legacy_query_syntax()))
    }

    fn json_tokenizer_mode(&self) -> Option<JsonTokenizerMode> {
        Some(self.mode)
    }
}

// The reserved type cannot start a valid legacy triplet, so existing queries
// never change meaning when this structured form is recognized.
const JSON_QUERY_PREFIX: &str = ",json,";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonStringQuery {
    json_path: String,
    query: String,
}

pub(crate) fn is_json_path_query(text: &str) -> bool {
    // Ordinary text can start with this prefix. Validate the payload before
    // treating the query as a JSON-path match.
    text.strip_prefix(JSON_QUERY_PREFIX)
        .is_some_and(|payload| serde_json::from_str::<JsonStringQuery>(payload).is_ok())
}

pub(crate) fn encode_json_query(json_path: &str, query: &str) -> lance_core::Result<String> {
    let query = JsonStringQuery {
        json_path: json_path.to_owned(),
        query: query.to_owned(),
    };
    Ok(format!(
        "{JSON_QUERY_PREFIX}{}",
        serde_json::to_string(&query)?
    ))
}

fn flatten_triplet(
    text: &str,
    mode: JsonTokenizerMode,
    tokenizer: &mut TextAnalyzer,
) -> Result<Vec<Token>, String> {
    let mut token_vec = Vec::new();
    if let Some(payload) = text.strip_prefix(JSON_QUERY_PREFIX) {
        let query: JsonStringQuery = serde_json::from_str(payload)
            .map_err(|error| format!("Invalid structured JSON FTS query: {error}"))?;
        append_query_tokens(
            &query.json_path,
            "str",
            &query.query,
            mode,
            tokenizer,
            &mut token_vec,
        )?;
        return Ok(token_vec);
    }

    for triple in text.split(';') {
        let parts: Vec<&str> = triple.splitn(3, ',').collect();
        if parts.len() != 3 {
            return Err(format!("Invalid triple format: {}", triple));
        }
        let field = parts[0];
        let v_type = parts[1];
        let value = parts[2];
        append_query_tokens(field, v_type, value, mode, tokenizer, &mut token_vec)?;
    }
    Ok(token_vec)
}

fn append_query_tokens(
    field: &str,
    v_type: &str,
    value: &str,
    mode: JsonTokenizerMode,
    tokenizer: &mut TextAnalyzer,
    token_vec: &mut Vec<Token>,
) -> Result<(), String> {
    let (field, index_tokens) = match mode {
        JsonTokenizerMode::SingleDocument => (field.to_string(), Vec::new()),
        JsonTokenizerMode::FlattenedSubDocs => normalize_flattened_json_path(field)?,
    };

    for index_token in index_tokens {
        token_vec.push(Token {
            offset_from: 0,
            offset_to: 0,
            position: token_vec.len(),
            text: index_token,
            position_length: 1,
        });
    }

    match v_type {
        "number" | "bool" | "null" => {
            token_vec.push(Token {
                offset_from: 0,
                offset_to: 0,
                position: token_vec.len(),
                text: format!("{},{},{}", field, v_type, value),
                position_length: 1,
            });
        }
        "str" => {
            let mut tokens = tokenizer.token_stream(value);
            while let Some(token) = tokens.next() {
                token_vec.push(Token {
                    offset_from: 0,
                    offset_to: 0,
                    position: token_vec.len(),
                    text: format!("{},{},{}", field, v_type, token.text),
                    position_length: 1,
                });
            }
        }
        _ => return Err(format!("Invalid triple type: {}", v_type)),
    }
    Ok(())
}

fn normalize_flattened_json_path(path: &str) -> Result<(String, Vec<String>), String> {
    let mut normalized = String::with_capacity(path.len());
    let mut index_tokens = Vec::new();
    let mut chars = path.chars();

    while let Some(ch) = chars.next() {
        if ch != '[' {
            normalized.push(ch);
            continue;
        }

        let mut array_index = String::new();
        let mut found_right_bracket = false;
        for bracket_ch in chars.by_ref() {
            if bracket_ch == ']' {
                found_right_bracket = true;
                break;
            }
            array_index.push(bracket_ch);
        }
        if !found_right_bracket {
            return Err(format!("missing right bracket in JSON path {path:?}"));
        }
        if array_index.is_empty() {
            return Err(format!("empty array index in JSON path {path:?}"));
        }
        if array_index != "*" {
            if !array_index.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(format!(
                    "unsupported array index {array_index:?} in JSON path {path:?}; \
                     expected a non-negative decimal index or '*'"
                ));
            }
            let index = array_index.parse::<usize>().map_err(|_| {
                format!("array index {array_index:?} in JSON path {path:?} does not fit in usize")
            })?;
            // Canonicalize leading zeros so equivalent indexes produce the same token.
            index_tokens.push(format!("{normalized}$idx,number,{index}"));
        }
        normalized.push('.');
    }

    Ok((normalized, index_tokens))
}

fn flatten_json(
    value: &Value,
    prefix: &str,
    out: &mut Vec<Token>,
    position: &mut usize,
    tokenizer: &mut TextAnalyzer,
) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let next_prefix = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{}.{}", prefix, k)
                };
                flatten_json(v, &next_prefix, out, position, tokenizer);
            }
        }
        Value::Array(arr) => {
            for v in arr.iter() {
                flatten_json(v, prefix, out, position, tokenizer);
            }
        }
        Value::String(text) => {
            let mut tokens = tokenizer.token_stream(text);
            while let Some(token) = tokens.next() {
                let token = Token {
                    offset_from: 0,
                    offset_to: 0,
                    position: *position,
                    text: format!("{},{},{}", prefix, "str", token.text),
                    position_length: 1,
                };
                *position += 1;
                out.push(token);
            }
        }
        _ => {
            let value_type = match value {
                Value::Null => "null",
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                _ => unreachable!(),
            };
            let token = Token {
                offset_from: 0,
                offset_to: 0,
                position: *position,
                text: format!("{},{},{}", prefix, value_type, value),
                position_length: 1,
            };
            *position += 1;
            out.push(token);
        }
    }
}

struct FlattenedJsonSubDocs {
    sub_docs: Vec<Vec<String>>,
    has_array: bool,
}

struct JsonFlattener<'a> {
    tokenizer: &'a mut TextAnalyzer,
    disable_cross_array_unnest: bool,
}

impl JsonFlattener<'_> {
    fn tokenize(&mut self, value: &Value) -> Vec<Vec<Token>> {
        self.flatten(value, "")
            .sub_docs
            .into_iter()
            .map(|sub_doc| {
                sub_doc
                    .into_iter()
                    .enumerate()
                    .map(|(position, text)| Token {
                        offset_from: 0,
                        offset_to: 0,
                        position,
                        text,
                        position_length: 1,
                    })
                    .collect()
            })
            .collect()
    }

    fn flatten(&mut self, value: &Value, prefix: &str) -> FlattenedJsonSubDocs {
        match value {
            Value::Object(map) => {
                let mut scalar_terms = Vec::new();
                let mut array_groups = Vec::new();
                for (key, child) in map {
                    let child_prefix = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    let child = self.flatten(child, &child_prefix);
                    if child.has_array {
                        if !child.sub_docs.is_empty() {
                            array_groups.push(child.sub_docs);
                        }
                    } else {
                        scalar_terms.extend(child.sub_docs.into_iter().flatten());
                    }
                }
                if array_groups.is_empty() {
                    return FlattenedJsonSubDocs {
                        sub_docs: if scalar_terms.is_empty() {
                            Vec::new()
                        } else {
                            vec![scalar_terms]
                        },
                        has_array: false,
                    };
                }
                let mut sub_docs = Vec::new();
                if self.disable_cross_array_unnest || array_groups.len() == 1 {
                    sub_docs.extend(array_groups.into_iter().flatten());
                } else {
                    cross_join_json_sub_docs(&array_groups, &mut Vec::new(), &mut sub_docs);
                }
                for sub_doc in &mut sub_docs {
                    sub_doc.extend(scalar_terms.iter().cloned());
                }
                FlattenedJsonSubDocs {
                    sub_docs,
                    has_array: true,
                }
            }
            Value::Array(values) => {
                let mut sub_docs = Vec::new();
                let child_prefix = format!("{prefix}.");
                for (array_index, child) in values.iter().enumerate() {
                    let mut child = self.flatten(child, &child_prefix);
                    for sub_doc in &mut child.sub_docs {
                        sub_doc.push(format!("{prefix}$idx,number,{array_index}"));
                    }
                    sub_docs.extend(child.sub_docs);
                }
                FlattenedJsonSubDocs {
                    sub_docs,
                    has_array: true,
                }
            }
            _ => {
                let terms = match value {
                    Value::String(text) => {
                        let mut terms = Vec::new();
                        let mut stream = self.tokenizer.token_stream(text);
                        while let Some(token) = stream.next() {
                            terms.push(format!("{prefix},str,{}", token.text));
                        }
                        terms
                    }
                    Value::Null => vec![format!("{prefix},null,null")],
                    Value::Bool(value) => vec![format!("{prefix},bool,{value}")],
                    Value::Number(value) => vec![format!("{prefix},number,{value}")],
                    _ => unreachable!(),
                };
                FlattenedJsonSubDocs {
                    sub_docs: if terms.is_empty() {
                        Vec::new()
                    } else {
                        vec![terms]
                    },
                    has_array: false,
                }
            }
        }
    }
}

fn cross_join_json_sub_docs(
    groups: &[Vec<Vec<String>>],
    current: &mut Vec<String>,
    results: &mut Vec<Vec<String>>,
) {
    let Some((group, remaining)) = groups.split_first() else {
        results.push(current.clone());
        return;
    };
    for child in group {
        let old_len = current.len();
        current.extend(child.iter().cloned());
        cross_join_json_sub_docs(remaining, current, results);
        current.truncate(old_len);
    }
}

struct OwnedTokenStream {
    tokens: Vec<Token>,
    index: usize,
}

impl OwnedTokenStream {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, index: 0 }
    }
}

impl TokenStream for OwnedTokenStream {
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

#[cfg(test)]
mod tests {
    use crate::scalar::inverted::query::{MatchQuery, PhraseQuery, try_collect_query_tokens};
    use crate::scalar::inverted::tokenizer::document_tokenizer::{
        DocType, JsonTokenizer, JsonTokenizerMode, LanceTokenizer, flatten_json, flatten_triplet,
    };
    use arrow_schema::{DataType, Field};
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::{ARROW_JSON_EXT_NAME, json_field};
    use lance_core::Error;
    use lance_tokenizer::{RawTokenizer, SimpleTokenizer, TextAnalyzer, Token};
    use rstest::rstest;
    use serde_json::Value;
    use std::collections::HashMap;

    /// A JSON column is tokenized as JSON whether it holds stored JSONB or
    /// Arrow JSON text; plain strings stay text.
    #[rstest]
    #[case::jsonb(json_field("doc", true), "json")]
    #[case::arrow_json_text(
        Field::new("doc", DataType::Utf8, true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )])),
        "json"
    )]
    #[case::plain_text(Field::new("doc", DataType::Utf8, true), "text")]
    fn test_doc_type_of_field(#[case] field: Field, #[case] expected: &str) {
        assert_eq!(DocType::try_from(&field).unwrap().as_ref(), expected);
    }

    #[test]
    fn test_json_tokenizer() {
        let text = r#"{
          "a": 1,
          "b": [
            {"c": "d"},
            {"c": "e"}
          ]
        }"#;
        let mut tokenizer =
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build());
        assert_eq!(
            tokenizer.json_tokenizer_mode(),
            Some(JsonTokenizerMode::SingleDocument)
        );
        let mut stream = tokenizer.token_stream_for_doc(text);

        let mut tokens: Vec<Token> = vec![];
        while let Some(token) = stream.next() {
            tokens.push(token.clone());
        }

        assert_eq!(tokens.len(), 3);
        assert_token(&tokens[0], 0, "a,number,1");
        assert_token(&tokens[1], 1, "b.c,str,d");
        assert_token(&tokens[2], 2, "b.c,str,e");
    }

    #[test]
    fn test_flatten_json_text() {
        let json = r#"{
              "a": 1,
              "b": [
                {"c": "hello world"},
                {"c": "e"}
              ],
              "c": true,
              "d": null,
              "e": {
                "f": 1.0
              }
          }"#;
        let value: Value = serde_json::from_str(json).unwrap();

        let mut tokens = vec![];
        let mut tokenizer = TextAnalyzer::builder(SimpleTokenizer::default()).build();
        let mut position = 0;
        flatten_json(&value, "", &mut tokens, &mut position, &mut tokenizer);

        assert_eq!(7, tokens.len());
        assert_token(&tokens[0], 0, "a,number,1");
        assert_token(&tokens[1], 1, "b.c,str,hello");
        assert_token(&tokens[2], 2, "b.c,str,world");
        assert_token(&tokens[3], 3, "b.c,str,e");
        assert_token(&tokens[4], 4, "c,bool,true");
        assert_token(&tokens[5], 5, "d,null,null");
        assert_token(&tokens[6], 6, "e.f,number,1.0");
    }

    #[test]
    fn test_flatten_triplet() {
        let text = r#"a,number,1;b.c,str,d;b.c,str,e;d,str,hello world;e,number,1.0"#;
        let mut tokenizer = TextAnalyzer::builder(SimpleTokenizer::default()).build();
        let tokens =
            flatten_triplet(text, JsonTokenizerMode::SingleDocument, &mut tokenizer).unwrap();

        assert_eq!(tokens.len(), 6);
        assert_token(&tokens[0], 0, "a,number,1");
        assert_token(&tokens[1], 1, "b.c,str,d");
        assert_token(&tokens[2], 2, "b.c,str,e");
        assert_token(&tokens[3], 3, "d,str,hello");
        assert_token(&tokens[4], 4, "d,str,world");
        assert_token(&tokens[5], 5, "e,number,1.0");
    }

    #[rstest]
    #[case::semicolon("code", "x;y")]
    #[case::comma_key("a,b", "getUserName")]
    #[case::unicode("名,前", "文字;列")]
    #[case::root("", "root; value,")]
    #[case::prefix("code", r#",json,{"query":"foo;bar"}"#)]
    fn test_structured_json_query_matches_document_tokens(
        #[case] json_path: &str,
        #[case] text: &str,
    ) {
        let query = MatchQuery::new(text.to_string())
            .with_json_path(json_path)
            .unwrap();
        let serialized = serde_json::to_string(&query).unwrap();
        let restored: MatchQuery = serde_json::from_str(&serialized).unwrap();
        assert_eq!(query, restored);

        let document = if json_path.is_empty() {
            serde_json::json!(text)
        } else {
            serde_json::json!({json_path: text})
        };
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(JsonTokenizer::new(
            TextAnalyzer::builder(RawTokenizer::default()).build(),
        ));
        let documents = tokenizer
            .token_streams_for_doc(&document.to_string())
            .unwrap();
        let tokens = try_collect_query_tokens(&restored.terms, &mut tokenizer).unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(tokens.len(), documents[0].len());
        for (index, token) in documents[0].iter().enumerate() {
            assert_eq!(tokens.get_token(index), token.text);
            assert_eq!(tokens.position(index) as usize, token.position);
        }
    }

    #[test]
    fn test_structured_json_phrase_query_keeps_positions() {
        let query = PhraseQuery::new("red fox;".to_string())
            .with_json_path("a,b")
            .unwrap();
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(JsonTokenizer::new(
            TextAnalyzer::builder(SimpleTokenizer::default()).build(),
        ));
        let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer).unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens.get_token(0), "a,b,str,red");
        assert_eq!(tokens.get_token(1), "a,b,str,fox");
        assert_eq!(tokens.position(0), 0);
        assert_eq!(tokens.position(1), 1);
    }

    #[rstest]
    #[case::fuzzy(Some(1), 0, "fuzziness=1")]
    #[case::automatic(None, 0, "fuzziness=None")]
    #[case::prefix(Some(0), 1, "prefix_length=1")]
    fn test_structured_json_query_rejects_fuzzy_options(
        #[case] fuzziness: Option<u32>,
        #[case] prefix_length: u32,
        #[case] expected: &str,
    ) {
        let error = MatchQuery::new("x;y".to_string())
            .with_fuzziness(fuzziness)
            .with_prefix_length(prefix_length)
            .with_json_path("a,b")
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected), "{error}");
    }

    #[test]
    fn test_fuzzy_json_keeps_analyzer_and_rejects_structured_input() {
        let query = MatchQuery::new("x;y".to_string())
            .with_json_path("a,b")
            .unwrap();
        let tokenizer = JsonTokenizer::new(TextAnalyzer::builder(RawTokenizer::default()).build());
        let mut tokenizer = tokenizer.explicit_fuzzy_query_tokenizer().unwrap();
        let error = try_collect_query_tokens(&query.terms, &mut tokenizer)
            .err()
            .expect("legacy query syntax must reject structured queries");
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("json_path requires fuzziness=0"));
        let tokens = try_collect_query_tokens("code,str,Fox Den", &mut tokenizer).unwrap();
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens.get_token(0), "code,str,Fox Den");
    }

    #[rstest]
    #[case::missing_type("brown", "Invalid triple format: brown")]
    #[case::invalid_type("title,string,brown", "Invalid triple type: string")]
    #[case::empty_payload(",json,", "Invalid structured JSON FTS query")]
    #[case::malformed_payload(",json,{", "Invalid structured JSON FTS query")]
    #[case::missing_path(r#",json,{"query":"x;y"}"#, "missing field")]
    #[case::non_string_path(r#",json,{"json_path":1,"query":"x;y"}"#, "expected a string")]
    #[case::unknown_option(
        r#",json,{"json_path":"code","query":"x;y","extra":true}"#,
        "unknown field"
    )]
    fn test_invalid_json_search_query(#[case] query: &str, #[case] expected_message: &str) {
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(JsonTokenizer::new(
            TextAnalyzer::builder(SimpleTokenizer::default()).build(),
        ));
        let error = try_collect_query_tokens(query, &mut tokenizer)
            .err()
            .expect("invalid JSON search query should fail");

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected_message), "{error}");
    }

    #[test]
    fn test_flattened_mode_rejects_single_document_stream() {
        let mut tokenizer =
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs);
        let mut stream = tokenizer.token_stream_for_doc(r#"{"a":1}"#);
        let error = stream
            .try_next()
            .expect_err("flattened mode must not use the single-document API");

        assert!(error.contains("requires token_streams_for_doc"), "{error}");
        assert!(stream.try_next().unwrap().is_none());
    }

    #[rstest]
    #[case::exact(
        "foo[00].bar[01],str,y",
        &[
            "foo$idx,number,0",
            "foo..bar$idx,number,1",
            "foo..bar.,str,y",
        ]
    )]
    #[case::wildcard("foo[*].bar[*],str,y", &["foo..bar.,str,y"])]
    fn test_flattened_json_search_paths(
        #[case] query: &str,
        #[case] expected_tokens: &[&str],
        #[values(false, true)] structured: bool,
    ) {
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs),
        );
        let query = if structured {
            MatchQuery::new("y".to_string())
                .with_json_path(query.strip_suffix(",str,y").unwrap())
                .unwrap()
                .terms
        } else {
            query.to_string()
        };
        let tokens = try_collect_query_tokens(&query, &mut tokenizer).unwrap();
        let actual_tokens = (0..tokens.len())
            .map(|index| tokens.get_token(index))
            .collect::<Vec<_>>();

        assert_eq!(actual_tokens, expected_tokens);
    }

    #[test]
    fn test_structured_flattened_json_search_path_with_comma() {
        let query = MatchQuery::new("x;y".to_string())
            .with_json_path("foo[0].a,b")
            .unwrap();
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            JsonTokenizer::new(TextAnalyzer::builder(RawTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs),
        );
        let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer).unwrap();
        let actual = (0..tokens.len())
            .map(|index| (tokens.get_token(index), tokens.position(index)))
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            vec![("foo$idx,number,0", 0), ("foo..a,b,str,x;y", 1)]
        );
    }

    #[rstest]
    #[case::empty_index("a[],str,x", "empty array index")]
    #[case::missing_right_bracket("a[0,str,x", "missing right bracket")]
    #[case::non_numeric_index("a[foo],str,x", "unsupported array index")]
    #[case::negative_index("a[-1],str,x", "unsupported array index")]
    #[case::floating_point_index("a[1.2],str,x", "unsupported array index")]
    fn test_invalid_flattened_json_search_path(
        #[case] query: &str,
        #[case] expected_message: &str,
    ) {
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs),
        );
        let error = try_collect_query_tokens(query, &mut tokenizer)
            .err()
            .expect("invalid JSON path should fail");

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected_message), "{error}");
    }

    #[test]
    fn test_flattened_json_rejects_overflowing_array_index() {
        let index = (usize::MAX as u128 + 1).to_string();
        let query = format!("a[{index}],str,x");
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs),
        );
        let error = try_collect_query_tokens(&query, &mut tokenizer)
            .err()
            .expect("overflowing JSON path index should fail");

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("does not fit in usize"),
            "{error}"
        );
    }

    #[test]
    fn test_flattened_json_preserves_nested_array_paths() {
        assert_sub_docs(
            r#"{"foo":[{"bar":["x","y"]},{"bar":"z"}]}"#,
            false,
            &[
                "foo$idx,number,0;foo..bar$idx,number,0;foo..bar.,str,x",
                "foo$idx,number,0;foo..bar$idx,number,1;foo..bar.,str,y",
                "foo$idx,number,1;foo..bar,str,z",
            ],
        );
    }

    #[test]
    fn test_flattened_json_empty_and_null_values() {
        assert_sub_docs(
            r#"{"empty_array":[],"empty_object":{},"array":[null],"object":{"null":null}}"#,
            false,
            &["array$idx,number,0;array.,null,null;object.null,null,null"],
        );
        assert_sub_docs(r#"{"empty_array":[],"empty_object":{}}"#, false, &[]);
    }

    #[rstest]
    #[case::cartesian_product(
        false,
        &[
            "a$idx,number,0;a.,str,x;b$idx,number,0;b.,str,u;c,number,1",
            "a$idx,number,0;a.,str,x;b$idx,number,1;b.,str,v;c,number,1",
            "a$idx,number,1;a.,str,y;b$idx,number,0;b.,str,u;c,number,1",
            "a$idx,number,1;a.,str,y;b$idx,number,1;b.,str,v;c,number,1",
        ],
    )]
    #[case::independent_siblings(
        true,
        &[
            "a$idx,number,0;a.,str,x;c,number,1",
            "a$idx,number,1;a.,str,y;c,number,1",
            "b$idx,number,0;b.,str,u;c,number,1",
            "b$idx,number,1;b.,str,v;c,number,1",
        ],
    )]
    fn test_sibling_array_expansion(
        #[case] disable_cross_array_unnest: bool,
        #[case] expected_sub_docs: &[&str],
    ) {
        assert_sub_docs(
            r#"{"a":["x","y"],"b":["u","v"],"c":1}"#,
            disable_cross_array_unnest,
            expected_sub_docs,
        );
    }

    fn assert_token(token: &Token, position: usize, text: &str) {
        assert_eq!(
            token.position, position,
            "expected position {position} but {token:?}"
        );
        assert_eq!(
            token.text.as_str(),
            text,
            "expected text {text} but {token:?}"
        );
    }

    fn assert_sub_docs(json: &str, disable_cross_array_unnest: bool, expected: &[&str]) {
        let mut actual =
            JsonTokenizer::new(TextAnalyzer::builder(SimpleTokenizer::default()).build())
                .with_mode(JsonTokenizerMode::FlattenedSubDocs)
                .with_disable_cross_array_unnest(disable_cross_array_unnest)
                .token_streams_for_doc(json)
                .unwrap()
                .into_iter()
                .map(|tokens| sorted_tokens(tokens.into_iter().map(|token| token.text)))
                .collect::<Vec<_>>();
        actual.sort();
        let mut expected = expected
            .iter()
            .map(|sub_doc| sorted_tokens(sub_doc.split(';')))
            .collect::<Vec<_>>();
        expected.sort();
        assert_eq!(actual, expected);
    }

    fn sorted_tokens(tokens: impl IntoIterator<Item = impl Into<String>>) -> Vec<String> {
        let mut tokens = tokens.into_iter().map(Into::into).collect::<Vec<String>>();
        tokens.sort();
        tokens
    }
}
