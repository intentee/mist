use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rerun-if-env-changed=CUDA_PATH");

    env::var_os("CUDA_PATH")
        .map(PathBuf::from)
        .into_iter()
        .for_each(|cuda_path| {
            println!(
                "cargo::rustc-link-search=native={}",
                cuda_path.join("lib").join("stubs").display()
            );
        });
}
