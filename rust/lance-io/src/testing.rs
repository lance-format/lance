// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
use std::fmt::{self, Display, Formatter};
use std::future::Future;
use std::ops::Range;

use bytes::Bytes;
use futures::stream::BoxStream;
use lance_derive::async_trait;
use mockall::mock;

use crate::storage::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StorageResult, StorageBackend,
};

mock! {
    pub StorageBackend {}

    #[async_trait]
    impl StorageBackend for StorageBackend {
        async fn put_opts(&self, location: &Path, bytes: PutPayload, opts: PutOptions) -> StorageResult<PutResult>;
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>>;
        fn get_opts<'life0, 'life1, 'async_trait>(
            &'life0 self,
            location: &'life1 Path,
            options: GetOptions
        ) -> std::pin::Pin<Box<dyn Future<Output=StorageResult<GetResult> > +Send+'async_trait> > where
        Self: 'async_trait,
        'life0: 'async_trait,
        'life1: 'async_trait;
        async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> StorageResult<Vec<Bytes>>;
        fn delete_stream(&self, locations: BoxStream<'static, StorageResult<Path>>) -> BoxStream<'static, StorageResult<Path>>;
        fn list<'a>(&'a self, prefix: Option<&'a Path>) -> BoxStream<'static, StorageResult<ObjectMeta>>;
        fn list_with_offset<'a>(&'a self, prefix: Option<&'a Path>, offset: &'a Path) -> BoxStream<'static, StorageResult<ObjectMeta>>;
        async fn list_with_delimiter<'a, 'b>(&'a self, prefix: Option<&'b Path>) -> StorageResult<ListResult>;
        async fn list_paginated<'a, 'b>(&'a self, prefix: Option<&'b str>, options: PaginatedListOptions) -> StorageResult<PaginatedListResult>;
        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()>;
        async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> StorageResult<()>;
    }
}

impl std::fmt::Debug for MockStorageBackend {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "MockStorageBackend")
    }
}

impl Display for MockStorageBackend {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "MockStorageBackend")
    }
}
