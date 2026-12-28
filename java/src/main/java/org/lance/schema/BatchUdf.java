/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.lance.schema;

import org.apache.arrow.vector.VectorSchemaRoot;

/**
 * A user-defined function that computes new columns from a batch of existing rows.
 *
 * <p>The returned batch must have the same number of rows as the input and match the output schema
 * given to {@code Dataset.addColumns}. The input is owned and closed by the caller; the returned
 * root is closed by the caller after its data is handed to Lance.
 *
 * <p>Batches from different fragments may arrive out of order. Batches within a fragment stay in
 * order, and calls never overlap. Do not rely on state that assumes dataset order, such as a
 * running row counter.
 */
@FunctionalInterface
public interface BatchUdf {
  VectorSchemaRoot apply(VectorSchemaRoot input);
}
