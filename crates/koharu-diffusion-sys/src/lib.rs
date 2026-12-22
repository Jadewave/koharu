//! stable-diffusion.cpp's C API, resolved from the library the runtime loaded. The header is
//! copied verbatim from `RELEASE`.

#![allow(
    clippy::all,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unpredictable_function_pointer_comparisons
)]

/// The stable-diffusion.cpp release the header comes from, and the one `koharu-runtime` downloads.
pub const RELEASE: &str = "master-1275-3bde50d";

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
