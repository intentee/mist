use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_mixture_of_experts::Qwen3_5MixtureOfExperts;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[test]
fn unquantized_shared_expert_consumes_its_weights_without_scales() {
    let schema = Qwen3_5Architecture {
        mlp: Qwen3_5Mlp::MixtureOfExperts(Qwen3_5MixtureOfExperts {
            expert_count: 4,
            experts_per_token: 2,
            expert_intermediate_size: 128,
            shared_expert_intermediate_size: 128,
            expert_nvfp4_weight_global_scale_form: Nvfp4WeightGlobalScaleForm::F32OneElement,
            shared_expert_format: ProjectionFormat::Unquantized,
        }),
        ..tiny_qwen3_5_moe_architecture()
    }
    .decoder_layout_and_tensor_schemas()
    .unwrap()
    .tensor_schemas
    .consumed;

    assert_eq!(
        [
            "layers.0.mlp.shared_expert.gate_proj.weight",
            "layers.0.mlp.shared_expert.up_proj.weight",
            "layers.0.mlp.shared_expert.down_proj.weight",
            "layers.0.mlp.shared_expert.down_proj.weight_scale",
        ]
        .map(|expected_name| {
            schema
                .entries
                .iter()
                .find(|TensorSchemaEntry { name, .. }| name == expected_name)
                .map(|TensorSchemaEntry { shape, dtype, .. }| {
                    format!("{shape:?} {}", dtype.safetensors_dtype().tag())
                })
        }),
        [
            Some("[128, 128] BF16".to_owned()),
            Some("[128, 128] BF16".to_owned()),
            Some("[128, 128] BF16".to_owned()),
            None,
        ]
    );
}
