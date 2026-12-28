# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from enum import Enum

from .. import lance as _lance
from .builder import IndexConfig, IndicesBuilder
from .ivf import IvfModel
from .pq import PqModel

IndexSegmentDescription = _lance.indices.IndexSegmentDescription
IndexSegment = _lance.indices.IndexSegment
ScalarIndexEvaluation = _lance.indices.ScalarIndexEvaluation
IndexScanCoverage = _lance.indices.IndexScanCoverage
IndexScanHnswPartitionStatistics = _lance.indices.IndexScanHnswPartitionStatistics
IndexScanHnswStatistics = _lance.indices.IndexScanHnswStatistics
IndexScanIvfStatistics = _lance.indices.IndexScanIvfStatistics
IndexScanSegmentStatistics = _lance.indices.IndexScanSegmentStatistics
IndexScanEntryCount = _lance.indices.IndexScanEntryCount
IndexScanFtsStatistics = _lance.indices.IndexScanFtsStatistics
IndexScanScalarStatistics = _lance.indices.IndexScanScalarStatistics
IndexTermStatistics = _lance.indices.IndexTermStatistics
IndexLabelStatistics = _lance.indices.IndexLabelStatistics
IndexNGramStatistics = _lance.indices.IndexNGramStatistics
IndexScanStatistics = _lance.indices.IndexScanStatistics
PartitionArtifactBuilder = _lance.indices.PartitionArtifactBuilder

__all__ = [
    "IndicesBuilder",
    "IndexConfig",
    "PqModel",
    "IvfModel",
    "IndexFileVersion",
    "IndexSegment",
    "ScalarIndexEvaluation",
    "IndexSegmentDescription",
    "IndexScanCoverage",
    "IndexScanHnswPartitionStatistics",
    "IndexScanHnswStatistics",
    "IndexScanIvfStatistics",
    "IndexScanSegmentStatistics",
    "IndexScanEntryCount",
    "IndexScanFtsStatistics",
    "IndexScanScalarStatistics",
    "IndexTermStatistics",
    "IndexLabelStatistics",
    "IndexNGramStatistics",
    "IndexScanStatistics",
    "PartitionArtifactBuilder",
]


class IndexFileVersion(str, Enum):
    LEGACY = "Legacy"
    V3 = "V3"


class SupportedDistributedIndices(str, Enum):
    # Scalar index types
    BTREE = "BTREE"
    INVERTED = "INVERTED"

    # Precise vector index types supported by distributed merge
    IVF_FLAT = "IVF_FLAT"
    IVF_PQ = "IVF_PQ"
    IVF_SQ = "IVF_SQ"

    # Deprecated generic placeholder (kept for backward compatibility)
    VECTOR = "VECTOR"
