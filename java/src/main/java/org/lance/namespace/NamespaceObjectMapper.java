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
package org.lance.namespace;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.fasterxml.jackson.datatype.jsr310.JavaTimeModule;
import org.openapitools.jackson.nullable.JsonNullableModule;

/**
 * Shared Jackson {@link ObjectMapper} for {@code org.lance.namespace.model} payloads exchanged
 * across JNI.
 */
final class NamespaceObjectMapper {
  static final ObjectMapper INSTANCE =
      new ObjectMapper()
          .registerModule(new JavaTimeModule())
          .registerModule(new JsonNullableModule())
          .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false)
          .disable(SerializationFeature.WRITE_DATES_AS_TIMESTAMPS);

  private NamespaceObjectMapper() {}

  static <T> T fromJson(String json, Class<T> clazz) throws JsonProcessingException {
    return INSTANCE.readValue(json, clazz);
  }

  static String toJson(Object value) throws JsonProcessingException {
    return INSTANCE.writeValueAsString(value);
  }
}
