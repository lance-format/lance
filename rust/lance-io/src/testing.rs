// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
use std::fmt::{self, Display, Formatter};

use futures::stream::BoxStream;
use lance_derive::async_trait;
use mockall::mock;

use crate::storage::*;
mock! {
    pub StorageBackend {}

    #[async_trait]
    impl StorageBackend for StorageBackend {

    fn capabilities(&self) -> Capabilities;

    async fn stat(&self, path: &Path, opts: StatOptions) -> Result<Metadata>;
    fn read<'a,'b,'async_trait>(&'a self,path:&'b Path,opts:ReadOptions)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<ReadResponse>>+Send+'async_trait>> where Self:'async_trait,'a:'async_trait,'b:'async_trait;

    async fn write(
        &self,
        path: &Path,
        data: WritePayload,
        condition: WriteCondition,
    ) -> Result<Option<String>>;
    async fn writer(
        &self,
        path: &Path,
        condition: WriteCondition,
    ) -> Result<Box<dyn StorageWriter>>;

    async fn copy(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()>;
    async fn rename(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()>;

    fn list(&self, req: ListRequest) -> BoxStream<'static, Result<ListPage>>;
    async fn delete(&self, targets: &[DeleteTarget]) -> Result<DeleteReport>;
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
