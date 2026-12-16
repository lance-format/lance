# lance-io-ffi

A small, versioned C interface between Lance and independently compiled object store providers.
A provider exports the interface; Lance imports it through its object store registry. Both sides
must follow the same interface major version and use compatible target C ABIs. Rust dependencies,
allocators and async runtimes stay on their own side of the boundary.

External providers are explicitly registered under a URL scheme and serve authority-relative
object keys. The interface does not wrap existing Lance providers or carry custom URL-to-key
and prefix mappings.

ABI v1 is read-only (get, ranged get, head and paginated list) and experimental.
Compiler and platform combinations require validation; universal portability is not established.
See the crate documentation for the contract and examples.
