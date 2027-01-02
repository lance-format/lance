# Tokenizers

Currently, Lance has built-in support for ICU, Jieba, and Lindera. ICU uses built-in segmenter data. Jieba and Lindera require external language models.
If tokenization is needed, you can download language models by yourself.
You can specify the location where the language models are stored by setting the environment variable LANCE_LANGUAGE_MODEL_HOME.
If it's not set, the default value is

```bash
${system data directory}/lance/language_models
```

It also supports configuring user dictionaries,
which makes it convenient for users to expand their own dictionaries without retraining the language models.

## Inspect Query Tokenization

Use `lance.tokenize` to inspect the tokens that a full-text query will produce
without creating a dataset or index:

```python
import lance

tokens = lance.tokenize("the Cats and Dogs")
[(token.text, token.position) for token in tokens]
# [("cat", 0), ("dog", 2)]
```

Positions start at the first retained query token and preserve gaps left by stop
word removal and other filters. This is the same representation used for phrase
matching. The function accepts the tokenizer-related options supported by
`LanceDataset.create_scalar_index`, including custom stop words, n-grams, and the
code analyzer:

```python
tokens = lance.tokenize(
    "getUserName::value42",
    analyzer="code",
    split_identifiers=True,
    index_operators=True,
)
```

Options set to `None` use the selected analyzer profile's default. For example,
the code analyzer disables stemming and stop-word removal unless explicitly
overridden. The exception is `max_token_length`: omitting it keeps the default
length limit of 40 UTF-8 bytes, while `max_token_length=None` disables the limit.

The `simple`, `code`, and `icu/split` tokenizers keep combining marks attached to the
preceding word. For example, each treats `नमस्ते` as one word. With ASCII folding enabled,
both `"naïve"` and `"nai\u0308ve"` (an `i` followed by a combining diaeresis) produce
the search term `naive`. The length limit applies to the original UTF-8 spelling.

### Token length limit

`max_token_length` is an exclusive limit in UTF-8 bytes, not characters. Tokens
whose encoded length is at least the limit are removed. With the default of 40,
`"x" * 39` is retained, but `"x" * 40` is removed. Multibyte characters reach the
limit sooner: `"é" * 20` contains 20 characters but 40 UTF-8 bytes, so it is also
removed. To retain a 40-byte token, set `max_token_length` to at least 41 or use
`None` to disable the limit. This boundary applies to both the text and code
analyzers.

## ICU Tokenizer

ICU uses Unicode word boundary rules and bundled dictionary data for complex scripts. It is useful for mixed-language text and does not require downloading a language model.

```python
ds.create_scalar_index("text", "INVERTED", base_tokenizer="icu")
```

Use `icu/split` when mixed-language text also contains punctuation-delimited identifiers that should be searchable by part.

```python
ds.create_scalar_index("text", "INVERTED", base_tokenizer="icu/split")
```

## Code Analyzer

The code analyzer tokenizes code-like text so identifiers and operators can be
searched. Enable it with `analyzer="code"`; `base_tokenizer="code"` is
equivalent and infers the same profile:

```python
ds.create_scalar_index("source", "INVERTED", analyzer="code")
```

Indexes built with the code analyzer require FTS format v3. Older writers can
remove them, so [upgrade every writer](migration.md#upgrade-writers-before-using-newer-indices)
first.

Identifiers start with a Unicode letter, number or `_` and may also contain
combining marks. Other characters delimit identifiers. Punctuation such as
`@`, `#`, `$`, and the single period in `object.field` is dropped.

The code profile changes the defaults and adds four flags:

| Option | Default | Description |
| --- | --- | --- |
| `split_identifiers` | `False` | Split identifiers at underscores, case transitions, and boundaries between cased and uncased letters (for example `日本語Variable` into `日本語` and `Variable`). |
| `split_on_numerics` | `True` | Split subwords at Unicode letter/number boundaries (for example `value42` into `value` and `42`, or `x²` into `x` and `²` before ASCII folding). |
| `preserve_original` | `True` | Index the complete identifier in addition to its subwords. |
| `index_operators` | `False` | Index operators such as `::`, `->`, and `!=`. |

With `index_operators=True`, a leading `<` or `>` forms its own token.
In `Vec<Vec<i32>>`, the closing brackets occupy consecutive positions, so a
phrase query for `Vec<i32>` finds the inner type. The same rule applies to
shifts and comparisons. Both `a<-1` and `a < -1` produce the tokens `a`,
`<`, `-`, and `1`, even in languages that use `<-` for assignment. The
tokenizer also recognizes `?.`, `..`, `..=`, and `...` as distinct operators.

To search for an operator sequence, use a phrase query with `with_position=True`
on the index. A phrase query for `>>` matches two consecutive `>` tokens,
including `> >`. A match query for `>>` can also find a single `>`.

`split_on_numerics` and `preserve_original` only take effect when
`split_identifiers=True`. The code profile disables stemming and stop-word
removal.

By default, **identifiers of 40 UTF-8 bytes or more are dropped**. For example,
a search for `AbstractSingletonProxyFactoryBeanTransactionInterceptorConfig`
will miss the class declaration. To keep the full name, set
`max_token_length=128` when creating the index, or use `None` to disable the
[length limit](#token-length-limit). Splitting happens before filtering, so
shorter subwords can survive even when `preserve_original=True` cannot keep
the full name.

Because `split_identifiers` defaults to `False`, `getUserName` is not found by
`user`; enable splitting to match subwords:

```python
tokens = lance.tokenize("getUserName::value42", analyzer="code")
[(token.text, token.position) for token in tokens]
# [("getusername", 0), ("value42", 1)]

tokens = lance.tokenize(
    "getUserName::value42",
    analyzer="code",
    split_identifiers=True,
    index_operators=True,
)
[(token.text, token.position) for token in tokens]
# [("getusername", 0), ("get", 0), ("user", 1), ("name", 2),
#  ("::", 3), ("value42", 4), ("value", 4), ("42", 5)]
```

When identifiers are split, subwords are assigned consecutive positions starting
at the identifier's position, and the preserved original identifier is stored at
the first position. With `with_position=True`, phrase queries can match
subword sequences inside a single identifier, such as `'user name'` within
`getUserName`.

For an exact phrase that continues past a split identifier, keep the case
boundaries or spell out the subwords. In `getUserName(request)`, the tokens
`getusername` and `get` start at position 0, followed by `user` at 1, `name`
at 2 and `request` at 3. Both `"getUserName request"` and
`"get user name request"` match. The phrase `"getusername request"` expects
`request` at position 1, so it misses the call even though `getusername`
alone matches.

For BM25 scoring, tokens at the same position in split code identifiers count
once toward document length, whether or not positions are stored. The preserved
original remains searchable and contributes to term frequency. For example,
`getUserName`, `get_user_name`, and `get user name` each have length 3. The
average document length uses the sum of these discounted lengths divided by
the document count.

Rebuild existing code indices to apply this normalization to all documents.
Appending data or optimizing an index retains the lengths stored in existing
partitions.

## Language Models of Jieba

### Downloading the Model

```bash
python -m lance.download jieba
```

The language model is stored by default in `${LANCE_LANGUAGE_MODEL_HOME}/jieba/default`.

### Using the Model

```python
ds.create_scalar_index("text", "INVERTED", base_tokenizer="jieba/default")
```

### User Dictionaries

Create a file named config.json in the root directory of the current model.

```json
{
    "main": "dict.txt",
    "users": ["path/to/user/dict.txt"]
}
```

- The "main" field is optional. If not filled, the default is "dict.txt".
- "users" is the path of the user dictionary. For the format of the user dictionary, please refer to https://github.com/messense/jieba-rs/blob/main/jieba/src/data/dict.txt.

## Language Models of Lindera

### Downloading the Model

```bash
python -m lance.download lindera -l [ipadic|ko-dic|unidic]
```

Note that the language models of Lindera need to be compiled. Please install lindera-cli first, at the version of the lindera crate that Lance uses, because other major versions write a dictionary format Lance cannot read:

```bash
cargo install lindera-cli --version 3.0.7 --locked
```

The command also writes a `config.yml` next to the compiled dictionary, so `base_tokenizer="lindera/<model>"` works without further setup.

The language model is stored by default in ${LANCE_LANGUAGE_MODEL_HOME}/lindera/[ipadic|ko-dic|unidic]

### Using the Model

```python
ds.create_scalar_index("text", "INVERTED", base_tokenizer="lindera/ipadic")
```

### User Dictionaries

Create a file named config.yml in the root directory of your model, or specify a custom YAML file using the `LINDERA_CONFIG_PATH` environment variable.
If both are provided, the config.yml in the root directory will be used.
For more detailed configuration methods, see the lindera documentation at https://github.com/lindera/lindera/.

```yaml
segmenter:
    mode: "normal"
    dictionary: /path/to/lindera/ipadic/main
```

## Create your own language model

Put your language model into `LANCE_LANGUAGE_MODEL_HOME`.
