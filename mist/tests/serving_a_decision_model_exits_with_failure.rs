use std::process::Command;

use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;

#[test]
fn serving_a_decision_model_exits_with_failure() {
    assert_eq!(
        Command::new(env!("CARGO_BIN_EXE_mist"))
            .args(["serve", Kev0_8b::default().served_model_id(), "127.0.0.1:0"])
            .status()
            .unwrap()
            .code(),
        Some(1)
    );
}
