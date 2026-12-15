# Contributing to Java

The Java bindings and SDK for Lance are located in the `java/` directory as a standard Maven project backed by Rust JNI bindings:

- Pure Java code and tests: `java/src/main/java` and `java/src/test/java`
- Rust JNI bindings: `java/lance-jni`

## Prerequisites

- **JDK 11+**: `java/pom.xml` targets Java 11 (`maven.compiler.release` 11).
- **Rust toolchain**: Install Rust from the [official documentation](https://www.rust-lang.org/tools/install) and match the version specified in the repository's `rust-toolchain.toml`.
- **Protocol Buffers (`protoc` 3.20+)**: Required because the Java bindings enable Substrait.
- **Maven Wrapper**: Use `./mvnw` inside `java/` rather than system `mvn` so the expected Maven version is used.

## Building

Run the following commands from the `java/` directory:

- **Standard build (Java + JNI):**

  ```bash
  ./mvnw clean package
  ```

- **Java-only build (skip JNI compilation):**

  ```bash
  ./mvnw clean package -Dskip.build.jni=true
  ```

- **Release build (optimized native library):**

  ```bash
  ./mvnw clean package -Drust.release.build=true
  ```

- **Rust JNI only:**

  ```bash
  cd lance-jni && cargo build
  ```

- **Compile without packaging:**

  ```bash
  ./mvnw compile
  ```

## Testing

- **Run the test suite:**

  ```bash
  ./mvnw test
  ```

- **Run a single test class:**

  ```bash
  ./mvnw test -Dtest=DatasetTest
  ```

## Formatting and Linting

The Java module uses the Spotless Maven plugin to format code and check license headers (run automatically during the `validate` phase).

- **Format Java and Rust JNI code:**

  ```bash
  ./mvnw spotless:apply
  cargo fmt --manifest-path ./lance-jni/Cargo.toml --all
  ```

- **Check Java formatting only:**

  ```bash
  ./mvnw spotless:check
  ```

- **Lint Rust JNI code:**

  ```bash
  cargo clippy --tests --manifest-path ./lance-jni/Cargo.toml
  ```

## IDE Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/lance-format/lance.git
   ```

2. Import the `java/` directory as a Maven project in IntelliJ IDEA, Eclipse, or another Java IDE.
3. Install the Rust plugin in your IDE for `java/lance-jni` development.

## API and Documentation Conventions

- Encapsulate optional or related parameters in `XxxOptions` / `XxxParams` builders rather than expanding method argument lists.
- Use strongly-typed enums with explicit Rust wire-format serialization (such as `toRustString()`) instead of raw strings, and test all enum values across the JNI boundary.
- Use JavaBean-style `getXXX()` naming for getter methods.
- Document defaults, constraints, and invariants in Javadoc so users do not need to read the Rust source code to understand API behavior.
