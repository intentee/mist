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
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;
use mist_supported_models::supported_models::SupportedModels;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

#[model_trial(
    models = [
        ClefFlash,
        Decision2Eos0_8b,
        Decision2Eos0_8bNvfp4,
        Decision2Kai0_6b,
        Kev0_8b,
        Kev27bNvfp4,
        OpenJev1_1Fp4,
        Qwen3_5_0_8b,
        Qwen3_6_35bA3b,
        Qwen3_8_27b
    ],
    fixture = Checkpoint
)]
fn declared_warmup_token_is_one_token_of_the_published_tokenizer(
    ProvisionedCheckpoint {
        served_model_id,
        tokenizer: OpenedTokenizer {
            model_tokenizer, ..
        },
        ..
    }: &ProvisionedCheckpoint,
) {
    let warmup_token_id =
        SupportedModels::default()
            .model(served_model_id)
            .map(|supported_model| {
                model_tokenizer.token_id(supported_model.variant().warmup_token_text())
            });

    assert!(matches!(&warmup_token_id, Ok(Ok(_))), "{warmup_token_id:?}");
}
