use std::{
    env,
    path::{Path, PathBuf},
};

use anyhow::Result;
use koharu_bindgen::Generator;

const HEADER: &str = "wrapper.h";
const PUBLIC_HEADERS: &[&str] = &["include/stable-diffusion.h"];
/// stable-diffusion.cpp's API: everything its header declares, but not the C library functions of
/// the system headers it includes, which the library doesn't export.
const API_HEADER: &str = r".*[\\/]stable-diffusion\.h";

fn main() -> Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={HEADER}");
    for path in PUBLIC_HEADERS {
        println!("cargo:rerun-if-changed={path}");
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);

    generate_bindings(&manifest_dir, &out_dir)?;
    Ok(())
}

fn generate_bindings(manifest_dir: &Path, out_dir: &Path) -> Result<()> {
    let include_dir = manifest_dir.join("include");
    Generator::from_header(manifest_dir.join(HEADER), "stable-diffusion")
        .with_bindgen(|builder| {
            builder
                .clang_arg(format!("-I{}", include_dir.display()))
                .layout_tests(false)
                .derive_partialeq(true)
                .allowlist_file(API_HEADER)
                .prepend_enum_name(false)
        })
        .write_to_file(out_dir.join("bindings.rs"))
}
