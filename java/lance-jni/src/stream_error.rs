// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Preserve structured scan errors before Arrow's C stream flattens them into errno and text.

use arrow_array::RecordBatch;
use futures::{StreamExt, stream::BoxStream};
use jni::{
    JNIEnv, JavaVM,
    objects::{GlobalRef, JObject, JObjectArray},
};
use lance::Error as LanceError;
use lance_io::stream::{RecordBatchStream, RecordBatchStreamAdapter};

use crate::error::Result;

/// The global reference lives with this stream, independently of its scanner or pending task.
/// The Java reader reads the slot only after the synchronous C get_next callback returns.
pub(crate) struct StreamError {
    vm: JavaVM,
    code: GlobalRef,
}

impl StreamError {
    pub(crate) fn new(env: &JNIEnv, code: JObject) -> Result<Self> {
        Ok(Self {
            vm: env.get_java_vm()?,
            code: env.new_global_ref(code)?,
        })
    }

    pub(crate) fn wrap(
        self,
        stream: impl RecordBatchStream + Unpin + 'static,
    ) -> RecordBatchStreamAdapter<BoxStream<'static, lance_core::Result<RecordBatch>>> {
        let schema = stream.schema();
        RecordBatchStreamAdapter::new(
            schema,
            stream
                .map(move |batch| {
                    batch.inspect_err(|error| {
                        // Only the failure path enters JNI; successful batches remain zero-copy.
                        if let Err(report_error) = self.record(error) {
                            log::warn!("Failed to preserve scan error category: {report_error}");
                        }
                    })
                })
                .boxed(),
        )
    }

    fn record(&self, error: &LanceError) -> Result<()> {
        let env = self.vm.attach_current_thread()?;
        let code = env.new_string(error.error_code())?;
        let slot: &JObjectArray = self.code.as_obj().into();
        env.set_object_array_element(slot, 0, code)?;
        Ok(())
    }
}
