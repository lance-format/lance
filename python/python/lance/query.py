# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors


import abc
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .lance import PyFullTextQuery


class FullTextQueryType(Enum):
    MATCH = "match"
    MATCH_PHRASE = "match_phrase"
    BOOST = "boost"
    MULTI_MATCH = "multi_match"
    COMBINED_FIELDS = "combined_fields"
    BOOLEAN = "boolean"


class FullTextOperator(Enum):
    AND = "AND"
    OR = "OR"


class DocumentGranularity(str, Enum):
    """The unit treated as one full-text-search document."""

    ROW = "row"
    LIST_ELEMENT = "list_element"


class Occur(Enum):
    SHOULD = "SHOULD"
    MUST = "MUST"
    MUST_NOT = "MUST_NOT"


class FullTextQuery(abc.ABC):
    _inner: PyFullTextQuery

    @property
    def inner(self) -> PyFullTextQuery:
        """
        Get the inner query object.

        Returns
        -------
        PyFullTextQuery
            The inner query object.
        """
        return self._inner

    @abc.abstractmethod
    def query_type(self) -> FullTextQueryType:
        """
        Get the query type of the query.

        Returns
        -------
        str
            The type of the query.
        """

    def __and__(self, other: "FullTextQuery") -> "FullTextQuery":
        """
        Combine two queries with a logical AND operation.

        Parameters
        ----------
        other : FullTextQuery
            The other query to combine with.

        Returns
        -------
        FullTextQuery
            A new query that combines both queries with AND.
        """
        return BooleanQuery([(Occur.MUST, self), (Occur.MUST, other)])

    def __or__(self, other: "FullTextQuery") -> "FullTextQuery":
        """
        Combine two queries with a logical OR operation.

        Parameters
        ----------
        other : FullTextQuery
            The other query to combine with.

        Returns
        -------
        FullTextQuery
            A new query that combines both queries with OR.
        """
        return BooleanQuery([(Occur.SHOULD, self), (Occur.SHOULD, other)])


class MatchQuery(FullTextQuery):
    def __init__(
        self,
        query: str,
        column: str,
        *,
        boost: float = 1.0,
        fuzziness: Optional[int] = 0,
        max_expansions: int = 50,
        operator: FullTextOperator = FullTextOperator.OR,
        prefix_length: int = 0,
        document_granularity: Optional[DocumentGranularity] = None,
        json_path: Optional[str] = None,
        last_as_prefix: bool = False,
    ):
        """
        Match query for full-text search.

        Parameters
        ----------
        query : str
            The query string to match against.
        column : str
            The name of the column to match against.
        boost : float, default 1.0
            The boost factor for the query.
            The score of each matching document is multiplied by this value.
        fuzziness : int, optional
            The maximum edit distance for each term in the match query.
            Omit this argument or pass ``0`` for exact term matching.
            With ``None``, an analyzed term of up to two characters allows zero
            edits. Terms of three to five characters allow one edit, and longer
            terms allow two.
        max_expansions : int, optional
            The maximum number of terms to consider for fuzzy matching.
            Defaults to 50.
        operator : FullTextOperator, default OR
            The operator to use for combining the query results.
            Can be either `AND` or `OR`.
            If `AND`, all terms in the query must match.
            If `OR`, at least one term in the query must match.
        prefix_length : int, default 0
            The number of beginning characters being unchanged for fuzzy matching.
            This is useful to achieve prefix matching.
        document_granularity : DocumentGranularity, optional
            Explicitly select row or deepest-list-element documents. If omitted,
            the indexed granularity is inferred. When both granularities are indexed
            for the field, specify this or select a logical index with the scanner's
            ``index_name`` option. With no index, ``ROW`` is used.
        json_path : str, optional
            JSON field path to search. When set, ``query`` is literal string
            content, so commas and semicolons do not need triplet escaping.
            Use an empty path for a root JSON string. Requires a whole-column
            JSON ``INVERTED`` index, ``fuzziness=0``, and ``prefix_length=0``.
            Without that index, the current flat-search fallback does not enforce
            the JSON path.
        last_as_prefix : bool, default False
            Match the last query term as a prefix, for search-as-you-type.
            ``"lazy wal"`` then matches ``lazy`` exactly, or as ``fuzziness``
            says, and every term that starts with ``wal``. Each matching term is
            scored with BM25. The prefix is the analyzed form of the term, so
            with stemming ``running`` matches terms starting with ``run``. The
            expansions share ``max_expansions``, which keeps the
            lexicographically smallest terms.

        Examples
        --------
        Search a JSON key containing a comma for code containing a semicolon:

        >>> query = MatchQuery("return x;", "document", json_path="a,b")
        """
        self._inner = PyFullTextQuery.match_query(
            query,
            column,
            boost=boost,
            fuzziness=fuzziness,
            max_expansions=max_expansions,
            operator=operator.value,
            prefix_length=prefix_length,
            document_granularity=(
                document_granularity.value if document_granularity is not None else None
            ),
            json_path=json_path,
            last_as_prefix=last_as_prefix,
        )

    def query_type(self) -> FullTextQueryType:
        return FullTextQueryType.MATCH


class PhraseQuery(FullTextQuery):
    def __init__(
        self,
        query: str,
        column: str,
        *,
        slop: int = 0,
        document_granularity: Optional[DocumentGranularity] = None,
    ):
        """
        Phrase query for full-text search.

        Parameters
        ----------
        query : str
            The query string to match against.
        column : str
            The name of the column to match against.
        slop : int, default 0
            The maximum number of intervening positions permitted in the phrase.
        document_granularity : DocumentGranularity, optional
            Explicitly select row or deepest-list-element documents. If omitted,
            the indexed granularity is inferred. When both granularities are indexed
            for the field, specify this or select a logical index with the scanner's
            ``index_name`` option. With no index, ``ROW`` is used.
        """
        self._inner = PyFullTextQuery.phrase_query(
            query,
            column,
            slop,
            document_granularity=(
                document_granularity.value if document_granularity is not None else None
            ),
        )

    def query_type(self) -> FullTextQueryType:
        return FullTextQueryType.MATCH_PHRASE


class BoostQuery(FullTextQuery):
    def __init__(
        self,
        positive: FullTextQuery,
        negative: FullTextQuery,
        *,
        negative_boost: float = 0.5,
    ):
        """
        Boost query for full-text search.

        Parameters
        ----------
        positive : dict
            The positive query object.
        negative : dict
            The negative query object.
        negative_boost : float, default 0.5
            The boost factor for the negative query.
        """
        self._inner = PyFullTextQuery.boost_query(
            positive.inner, negative.inner, negative_boost
        )

    def query_type(self) -> FullTextQueryType:
        return FullTextQueryType.BOOST


class MultiMatchQuery(FullTextQuery):
    def __init__(
        self,
        query: str,
        columns: list[str],
        *,
        boosts: Optional[list[float]] = None,
        operator: FullTextOperator = FullTextOperator.OR,
    ):
        """
        Multi-match query for full-text search.

        Parameters
        ----------
        query : str | list[Query]
            If a string, the query string to match against.
        columns : list[str]
            The list of columns to match against.
        boosts : list[float], optional
            The list of boost factors for each column. If not provided,
            all columns will have the same boost factor.
        operator : FullTextOperator, default OR
            The operator to use for combining the query results.
            Can be either `AND` or `OR`.
            It would be applied to all columns individually.
            For example, if the operator is `AND`,
            then the query "hello world" is equal to
            `match("hello AND world", column1) OR match("hello AND world", column2)`.
        """
        self._inner = PyFullTextQuery.multi_match_query(
            query, columns, boosts=boosts, operator=operator.value
        )

    def query_type(self) -> FullTextQueryType:
        return FullTextQueryType.MULTI_MATCH


class CombinedFieldsQuery(FullTextQuery):
    def __init__(
        self,
        query: str,
        columns: list[str],
        *,
        boosts: Optional[list[float]] = None,
        operator: FullTextOperator = FullTextOperator.OR,
    ):
        """
        Combined-fields (BM25F) query for full-text search.

        Unlike :class:`MultiMatchQuery`, which scores each column independently
        and keeps the best field (Elasticsearch ``best_fields``), this query
        treats the target columns as a single virtual field so that term
        statistics are blended across fields (Elasticsearch ``combined_fields``
        / Lucene ``CombinedFieldQuery``). This makes a term that is rare in one
        field but common in another score consistently, and lets a single query
        term match across fields (e.g. a first name in one column and a last
        name in another).

        Parameters
        ----------
        query : str
            The query string to match against.
        columns : list[str]
            The list of columns combined into the virtual field.
        boosts : list[float], optional
            Per-column weights aligned with ``columns``. Each weight must be
            ``>= 1`` (fractional weights allowed). If not provided, every column
            defaults to ``1.0``.
        operator : FullTextOperator, default OR
            The operator applied across the virtual field. If ``AND``, every
            term must appear in at least one column. If ``OR``, at least one
            term must match.

        Notes
        -----
        All target columns must share the same tokenizer/index configuration.

        At least one target column needs an FTS index. Columns without an
        index, and rows added since the last index build, are read from the
        data and scored together with the indexed rows.

        BM25F adds up each column's contribution for a whole row, so a column
        indexed only with
        ``document_granularity=DocumentGranularity.LIST_ELEMENT`` is rejected,
        because its element coordinates have no counterpart in the other columns
        and the result carries no ``_doc_index``. A column that has both indexes
        uses the row one.
        """
        self._inner = PyFullTextQuery.combined_fields_query(
            query, columns, boosts=boosts, operator=operator.value
        )

    def query_type(self) -> FullTextQueryType:
        return FullTextQueryType.COMBINED_FIELDS


class BooleanQuery(FullTextQuery):
    def __init__(self, queries: list[tuple[Occur, FullTextQuery]]):
        """
        Boolean query for full-text search.

        Parameters
        ----------
        queries : list[tuple(Occur, FullTextQuery)]
            The list of queries with their occurrence requirements. Every MUST
            clause must match and contributes its score; matching SHOULD scores
            are also added, while MUST_NOT clauses only exclude documents.
        """
        self._inner = PyFullTextQuery.boolean_query(
            [(occur.value, query.inner) for occur, query in queries]
        )

    def query_type(self) -> FullTextQueryType:
        return FullTextQueryType.BOOLEAN


@dataclass
class MinHashQuery:
    """A MinHash similarity search over a column with a MinHash LSH index.

    Pass it as ``nearest`` to :meth:`LanceDataset.to_table` or
    :meth:`LanceDataset.scanner`. The result carries a ``_distance`` column
    equal to ``1 - estimated Jaccard similarity`` between the query text and
    each row, ordered ascending; the number of rows is the scan ``limit``
    (default 10).

    Parameters
    ----------
    text : str
        The query text. It is tokenized and shingled exactly like the indexed
        rows, using the tokenizer stored in the index.
    column : str
        The column that has the MinHash LSH index.

    Examples
    --------
    >>> ds.to_table(nearest=MinHashQuery("some near duplicate text", "text"),
    ...             limit=10)  # doctest: +SKIP
    """

    text: str
    column: str
