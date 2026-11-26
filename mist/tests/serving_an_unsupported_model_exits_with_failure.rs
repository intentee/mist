use std::process::Command;

#[test]
fn serving_an_unsupported_model_exits_with_failure() {
    assert_eq!(
        Command::new(env!("CARGO_BIN_EXE_mist"))
            .args(["serve", "qwen3.5-0.9b", "127.0.0.1:0"])
            .status()
            .unwrap()
            .code(),
        Some(1)
    );
}
