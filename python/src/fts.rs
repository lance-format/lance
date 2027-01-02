// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod checked;
pub(crate) use checked::PyCheckedIndexedBm25;

use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::inverted::query::collect_query_tokens;
use lance_index::scalar::inverted::{DocumentGranularity, InvertedListFormatVersion};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use serde::Serialize;
use serde_json::{Map, Value};

fn extract_kwarg<'py, T>(kwargs: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: FromPyObjectOwned<'py>,
{
    kwargs
        .get_item(key)?
        .map(|value| value.extract::<T>().map_err(Into::into))
        .transpose()
}

#[derive(Serialize)]
pub(crate) struct FtsTokenizerOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    analyzer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    base_tokenizer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<String>,
    // The outer option tracks omission; the inner None explicitly disables the limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_token_length: Option<Option<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lower_case: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stem: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    remove_stop_words: Option<bool>,
    // Preserve omitted versus explicit None to match create-index keyword semantics.
    #[serde(skip_serializing_if = "Option::is_none")]
    custom_stop_words: Option<Option<Vec<String>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ascii_folding: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_ngram_length: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_ngram_length: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_only: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    split_identifiers: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    split_on_numerics: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preserve_original: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index_operators: Option<bool>,
}

impl FtsTokenizerOptions {
    pub(crate) fn from_kwargs(kwargs: &Bound<'_, PyDict>) -> PyResult<Self> {
        // Ordinary None values use profile defaults, matching tokenize(). Only
        // max_token_length and custom_stop_words distinguish None from omission.
        Ok(Self {
            analyzer: extract_kwarg(kwargs, "analyzer")?.flatten(),
            base_tokenizer: extract_kwarg(kwargs, "base_tokenizer")?.flatten(),
            language: extract_kwarg(kwargs, "language")?.flatten(),
            max_token_length: extract_kwarg(kwargs, "max_token_length")?,
            lower_case: extract_kwarg(kwargs, "lower_case")?.flatten(),
            stem: extract_kwarg(kwargs, "stem")?.flatten(),
            remove_stop_words: extract_kwarg(kwargs, "remove_stop_words")?.flatten(),
            custom_stop_words: extract_kwarg(kwargs, "custom_stop_words")?,
            ascii_folding: extract_kwarg(kwargs, "ascii_folding")?.flatten(),
            min_ngram_length: extract_kwarg(kwargs, "min_ngram_length")?.flatten(),
            max_ngram_length: extract_kwarg(kwargs, "max_ngram_length")?.flatten(),
            prefix_only: extract_kwarg(kwargs, "prefix_only")?.flatten(),
            split_identifiers: extract_kwarg(kwargs, "split_identifiers")?.flatten(),
            split_on_numerics: extract_kwarg(kwargs, "split_on_numerics")?.flatten(),
            preserve_original: extract_kwarg(kwargs, "preserve_original")?.flatten(),
            index_operators: extract_kwarg(kwargs, "index_operators")?.flatten(),
        })
    }

    /// Reject explicit options that contradict each other.
    fn validate(&self) -> PyResult<()> {
        match (self.analyzer.as_deref(), self.base_tokenizer.as_deref()) {
            (Some("text"), Some("code")) => {
                return Err(PyValueError::new_err(
                    "base_tokenizer='code' requires analyzer='code'",
                ));
            }
            (Some("code"), Some(base_tokenizer)) if base_tokenizer != "code" => {
                return Err(PyValueError::new_err(format!(
                    "analyzer='code' requires base_tokenizer='code', got '{base_tokenizer}'"
                )));
            }
            _ => {}
        }

        let uses_code_analyzer = match self.analyzer.as_deref() {
            Some("code") => true,
            Some("text") | None => self.base_tokenizer.as_deref() == Some("code"),
            Some(_) => true,
        };
        if !uses_code_analyzer
            && [
                self.split_identifiers,
                self.split_on_numerics,
                self.preserve_original,
                self.index_operators,
            ]
            .into_iter()
            .flatten()
            .any(|value| value)
        {
            return Err(PyValueError::new_err(
                "code analyzer flags require analyzer='code'",
            ));
        }
        Ok(())
    }

    pub(crate) fn apply(self, mut params: InvertedIndexParams) -> PyResult<InvertedIndexParams> {
        self.validate()?;

        if let Some(analyzer) = self.analyzer {
            params = params
                .analyzer(&analyzer)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(base_tokenizer) = self.base_tokenizer {
            params = params.base_tokenizer(base_tokenizer);
        }
        if let Some(language) = self.language {
            params = params.language(&language).map_err(|err| {
                PyValueError::new_err(format!("can't set tokenizer language to {language}: {err}"))
            })?;
        }
        if let Some(max_token_length) = self.max_token_length {
            params = params.max_token_length(max_token_length);
        }
        if let Some(lower_case) = self.lower_case {
            params = params.lower_case(lower_case);
        }
        if let Some(stem) = self.stem {
            params = params.stem(stem);
        }
        if let Some(remove_stop_words) = self.remove_stop_words {
            params = params.remove_stop_words(remove_stop_words);
        }
        if let Some(custom_stop_words) = self.custom_stop_words {
            params = params.custom_stop_words(custom_stop_words);
        }
        if let Some(ascii_folding) = self.ascii_folding {
            params = params.ascii_folding(ascii_folding);
        }
        if let Some(min_ngram_length) = self.min_ngram_length {
            params = params.ngram_min_length(min_ngram_length);
        }
        if let Some(max_ngram_length) = self.max_ngram_length {
            params = params.ngram_max_length(max_ngram_length);
        }
        if let Some(prefix_only) = self.prefix_only {
            params = params.ngram_prefix_only(prefix_only);
        }
        if let Some(split_identifiers) = self.split_identifiers {
            params = params.split_identifiers(split_identifiers);
        }
        if let Some(split_on_numerics) = self.split_on_numerics {
            params = params.split_on_numerics(split_on_numerics);
        }
        if let Some(preserve_original) = self.preserve_original {
            params = params.preserve_original(preserve_original);
        }
        if let Some(index_operators) = self.index_operators {
            params = params.index_operators(index_operators);
        }
        Ok(params)
    }
}

/// The explicit options of an FTS index build.
///
/// Field names are both the Python keywords and the keys of the index
/// parameters, and omitted options are not serialized.
#[derive(Serialize)]
struct FtsIndexOptions {
    #[serde(flatten)]
    tokenizer: FtsTokenizerOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    document_granularity: Option<DocumentGranularity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    covering_columns: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    with_position: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    block_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    memory_limit: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_workers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format_version: Option<u32>,
}

impl FtsIndexOptions {
    fn from_kwargs(kwargs: &Bound<'_, PyDict>) -> PyResult<Self> {
        let document_granularity = extract_kwarg::<Option<String>>(kwargs, "document_granularity")?
            .flatten()
            .map(|value| DocumentGranularity::try_from(value.as_str()))
            .transpose()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(Self {
            tokenizer: FtsTokenizerOptions::from_kwargs(kwargs)?,
            document_granularity,
            covering_columns: extract_kwarg(kwargs, "covering_columns")?.flatten(),
            with_position: extract_kwarg(kwargs, "with_position")?.flatten(),
            block_size: extract_kwarg(kwargs, "block_size")?.flatten(),
            memory_limit: extract_kwarg(kwargs, "memory_limit")?.flatten(),
            num_workers: extract_kwarg(kwargs, "num_workers")?.flatten(),
            format_version: extract_format_version(kwargs)?,
        })
    }

    /// Write the explicit options over `config`, keeping its other entries.
    fn write_into(&self, config: &mut Map<String, Value>) -> PyResult<()> {
        let Value::Object(options) =
            serde_json::to_value(self).map_err(|err| PyValueError::new_err(err.to_string()))?
        else {
            unreachable!("a struct serializes to a JSON object");
        };
        if options.contains_key("memory_limit") {
            // The older name of the same parameter; both at once are rejected.
            config.remove("worker_memory_limit_mb");
        }
        config.extend(options);
        Ok(())
    }
}

fn extract_format_version(kwargs: &Bound<'_, PyDict>) -> PyResult<Option<u32>> {
    let Some(value) = kwargs
        .get_item("format_version")?
        .filter(|value| !value.is_none())
    else {
        return Ok(None);
    };
    let value = if let Ok(value) = value.cast::<PyString>() {
        value.to_string_lossy().to_string()
    } else if let Ok(value) = value.extract::<u32>() {
        value.to_string()
    } else {
        return Err(PyValueError::new_err(
            "format_version must be 1, 2, 3, 'v1', 'v2', or 'v3'",
        ));
    };
    value
        .parse::<InvertedListFormatVersion>()
        .map(|version| Some(version.index_version()))
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Resolve the parameters of an FTS index built from keyword options alone.
pub(crate) fn resolve_fts_params(kwargs: &Bound<'_, PyDict>) -> PyResult<InvertedIndexParams> {
    let options = FtsIndexOptions::from_kwargs(kwargs)?;
    options.tokenizer.validate()?;
    let mut config = Map::new();
    options.write_into(&mut config)?;
    serde_json::from_value(Value::Object(config))
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Resolve the parameters of an FTS index built from an `IndexConfig`.
///
/// Explicit keyword options override the entries of `config`. The result stays
/// JSON, so an analyzer profile fills in only what neither of them sets, and
/// entries unknown to this version are passed on.
pub(crate) fn resolve_fts_config(config: &str, kwargs: &Bound<'_, PyDict>) -> PyResult<String> {
    let mut config: Map<String, Value> = serde_json::from_str(config)
        .map_err(|err| PyValueError::new_err(format!("invalid FTS index config: {err}")))?;
    FtsIndexOptions::from_kwargs(kwargs)?.write_into(&mut config)?;
    Ok(Value::Object(config).to_string())
}

/// A token produced by the full-text search query tokenizer.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct FtsToken {
    /// The token text after all configured filters have been applied.
    pub text: String,
    /// The position used by full-text query matching.
    pub position: u32,
}

#[pymethods]
impl FtsToken {
    fn __repr__(&self) -> String {
        format!("FtsToken(text={:?}, position={})", self.text, self.position)
    }
}

/// Tokenize a full-text search query without creating a dataset or index.
///
/// The tokenizer options are the same as the tokenizer-related options accepted by
/// ``LanceDataset.create_scalar_index(..., index_type="INVERTED")``. ``None`` uses
/// the selected analyzer profile's default, except ``max_token_length=None``, which
/// disables the length limit; omitting it keeps the default limit of 40 UTF-8 bytes.
/// This is an exclusive limit: tokens whose UTF-8 encoded length is at least the
/// limit are removed. Returned positions are normalized to the first retained token
/// while preserving gaps left by token filters.
///
/// Examples
/// --------
/// >>> import lance
/// >>> tokens = lance.tokenize("the Cats and Dogs")
/// >>> [(token.text, token.position) for token in tokens]
/// [('cat', 0), ('dog', 2)]
#[pyfunction]
#[pyo3(signature = (
    query,
    *,
    analyzer = None,
    base_tokenizer = None,
    language = None,
    max_token_length = Some(40),
    lower_case = None,
    stem = None,
    remove_stop_words = None,
    custom_stop_words = None,
    ascii_folding = None,
    min_ngram_length = None,
    max_ngram_length = None,
    prefix_only = None,
    split_identifiers = None,
    split_on_numerics = None,
    preserve_original = None,
    index_operators = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn tokenize(
    query: &str,
    analyzer: Option<String>,
    base_tokenizer: Option<String>,
    language: Option<String>,
    max_token_length: Option<usize>,
    lower_case: Option<bool>,
    stem: Option<bool>,
    remove_stop_words: Option<bool>,
    custom_stop_words: Option<Vec<String>>,
    ascii_folding: Option<bool>,
    min_ngram_length: Option<u32>,
    max_ngram_length: Option<u32>,
    prefix_only: Option<bool>,
    split_identifiers: Option<bool>,
    split_on_numerics: Option<bool>,
    preserve_original: Option<bool>,
    index_operators: Option<bool>,
) -> PyResult<Vec<FtsToken>> {
    let params = FtsTokenizerOptions {
        analyzer,
        base_tokenizer,
        language,
        max_token_length: Some(max_token_length),
        lower_case,
        stem,
        remove_stop_words,
        custom_stop_words: custom_stop_words.map(Some),
        ascii_folding,
        min_ngram_length,
        max_ngram_length,
        prefix_only,
        split_identifiers,
        split_on_numerics,
        preserve_original,
        index_operators,
    }
    .apply(InvertedIndexParams::default())?;

    let mut tokenizer = params
        .build()
        .map_err(|err| PyValueError::new_err(format!("Failed to build tokenizer: {err}")))?;
    let tokens = collect_query_tokens(query, &mut tokenizer);
    Ok((0..tokens.len())
        .map(|index| FtsToken {
            text: tokens.get_token(index).to_string(),
            position: tokens.position(index),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::ffi::CStr;

    fn with_kwargs<T>(kwargs: &CStr, f: impl FnOnce(&Bound<'_, PyDict>) -> T) -> T {
        Python::initialize();
        Python::attach(|py| {
            let kwargs = py.eval(kwargs, None, None).unwrap();
            f(kwargs.cast::<PyDict>().unwrap())
        })
    }

    #[test]
    fn test_explicit_options_override_config() {
        let config = json!({
            "stem": true,
            "with_position": true,
            "max_token_length": 7,
            "custom_stop_words": ["foo"],
            "covering_columns": ["id"],
            "block_size": 128,
            "format_version": 2,
            "unknown_option": 1,
        });
        let cases = [
            // Omitted
            (c"{}", json!({})),
            // None leaves the config as is
            (
                c"{'stem': None, 'with_position': None, 'block_size': None, 'format_version': None}",
                json!({}),
            ),
            // except for the two options where it is a value
            (
                c"{'max_token_length': None, 'custom_stop_words': None}",
                json!({"max_token_length": null, "custom_stop_words": null}),
            ),
            (
                c"{'stem': False, 'with_position': False}",
                json!({"stem": false, "with_position": false}),
            ),
            (
                c"{'custom_stop_words': [], 'covering_columns': []}",
                json!({"custom_stop_words": [], "covering_columns": []}),
            ),
            (
                c"{'format_version': 'v3', 'block_size': 256, 'document_granularity': 'ROW'}",
                json!({"format_version": 3, "block_size": 256, "document_granularity": "row"}),
            ),
        ];
        for (kwargs, overrides) in cases {
            let mut expected = config.clone();
            for (key, value) in overrides.as_object().unwrap() {
                expected[key] = value.clone();
            }
            let resolved = with_kwargs(kwargs, |kwargs| {
                resolve_fts_config(&config.to_string(), kwargs)
            })
            .unwrap();
            let resolved: Value = serde_json::from_str(&resolved).unwrap();
            assert_eq!(resolved, expected, "{kwargs:?}");
        }
    }

    #[test]
    fn test_explicit_memory_limit_replaces_its_older_name() {
        let config = r#"{"worker_memory_limit_mb": 64}"#;
        let resolved = with_kwargs(c"{'memory_limit': 128}", |kwargs| {
            resolve_fts_config(config, kwargs)
        })
        .unwrap();
        let params: InvertedIndexParams = serde_json::from_str(&resolved).unwrap();
        assert_eq!(params.explicit_memory_limit_mb(), Some(128));
    }

    #[test]
    fn test_analyzer_profile_keeps_config_values() {
        let config = r#"{"stem": true}"#;
        let resolved = with_kwargs(c"{'analyzer': 'code'}", |kwargs| {
            resolve_fts_config(config, kwargs)
        })
        .unwrap();
        let params: InvertedIndexParams = serde_json::from_str(&resolved).unwrap();
        assert_eq!(params, InvertedIndexParams::code().stem(true));
    }

    // The tokenizer builder used by `tokenize` is the reference.
    #[test]
    fn test_params_match_tokenizer_builder() {
        let cases = [
            c"{}",
            c"{'analyzer': 'code', 'split_identifiers': True, 'stem': True}",
            c"{'base_tokenizer': 'code', 'index_operators': True}",
            c"{'base_tokenizer': 'ngram', 'min_ngram_length': 2, 'prefix_only': True}",
            c"{'analyzer': 'text', 'base_tokenizer': 'whitespace', 'lower_case': False}",
            c"{'language': 'French', 'ascii_folding': False}",
            c"{'max_token_length': None, 'custom_stop_words': None, 'stem': None}",
            c"{'custom_stop_words': [], 'remove_stop_words': False}",
        ];
        for kwargs in cases {
            with_kwargs(kwargs, |options| {
                let expected = FtsTokenizerOptions::from_kwargs(options)
                    .unwrap()
                    .apply(InvertedIndexParams::default())
                    .unwrap();
                assert_eq!(resolve_fts_params(options).unwrap(), expected, "{kwargs:?}");
            });
        }
    }
}
