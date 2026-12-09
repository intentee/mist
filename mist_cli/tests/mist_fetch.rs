use mist_cli::mist_subcommand::MistSubcommand;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b_bf16::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_model_variant_openjev_1_1::openjev1_1_fp4::OpenJev1_1Fp4;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[model_trial(
    models = [
        ClefFlash,
        Decision2Eos0_8b,
        Decision2Eos0_8bNvfp4,
        Decision2Kai0_6b,
        Kev0_8b,
        Kev27bNvfp4,
        OpenJev1_1Fp4,
        Qwen3_5_0_8b
    ],
    fixture = Checkpoint
)]
fn fetching_the_model_retrieves_every_pinned_file(
    ProvisionedCheckpoint {
        served_model_id, ..
    }: &ProvisionedCheckpoint,
) {
    let fetched = MistSubcommand::Fetch {
        served_model_id: (*served_model_id).to_owned(),
    }
    .run();

    assert!(fetched.is_ok(), "{fetched:?}");
}
