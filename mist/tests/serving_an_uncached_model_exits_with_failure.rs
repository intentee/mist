use std::path::Path;
use std::process::Command;

use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[test]
fn serving_an_uncached_model_exits_with_failure() {
    assert_eq!(
        Command::new(env!("CARGO_BIN_EXE_mist"))
            .args([
                "serve",
                Qwen3_5_0_8b::default().served_model_id(),
                "127.0.0.1:0"
            ])
            .env(
                "HF_HUB_CACHE",
                Path::new(env!("CARGO_TARGET_TMPDIR")).join("empty_serving_cache"),
            )
            .status()
            .unwrap()
            .code(),
        Some(1)
    );
}
