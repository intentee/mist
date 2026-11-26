use std::path::Path;
use std::process::Command;

use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[test]
fn fetching_from_an_unreachable_hub_exits_with_failure() {
    let empty_cache = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unreachable_hub_cache");
    let status = Command::new(env!("CARGO_BIN_EXE_mist"))
        .args(["fetch", Qwen3_5_0_8b::default().served_model_id()])
        .env("HF_ENDPOINT", "http://127.0.0.1:1")
        .env("HF_HUB_CACHE", &empty_cache)
        .status()
        .unwrap();

    assert_eq!(status.code(), Some(1));
}
