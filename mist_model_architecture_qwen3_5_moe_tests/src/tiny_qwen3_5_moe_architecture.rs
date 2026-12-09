use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_mixture_of_experts::Qwen3_5MixtureOfExperts;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[must_use]
pub fn tiny_qwen3_5_moe_architecture() -> Qwen3_5Architecture {
    Qwen3_5Architecture {
        hidden_size: 128,
        mlp: Qwen3_5Mlp::MixtureOfExperts(Qwen3_5MixtureOfExperts {
            expert_count: 4,
            experts_per_token: 2,
            expert_intermediate_size: 128,
            shared_expert_intermediate_size: 128,
            expert_nvfp4_weight_global_scale_form: Nvfp4WeightGlobalScaleForm::F32OneElement,
            shared_expert_format: ProjectionFormat::Nvfp4(
                Nvfp4WeightGlobalScaleForm::F32OneElement,
            ),
        }),
        ..tiny_nvfp4_qwen3_5_architecture()
    }
}
