use std::num::NonZeroU32;

use mist_decision_kev::kev_backbone_layout_and_schemas::KevBackboneLayoutAndSchemas;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_lora_adapter_declaration::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::low_rank_adaptation::LowRankAdaptation;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::unquantized_projection_weights::UnquantizedProjectionWeights;

#[test]
fn kev_adapter_targets_every_projection_of_every_layer() {
    let KevBackboneLayoutAndSchemas {
        adapted_decoder_layout,
        ..
    } = KevBackboneLayoutAndSchemas::new(
        &tiny_qwen3_5_architecture(),
        &LoraAdapterLayout::new(NonZeroU32::MIN, 2.0, &F32Dtype),
    )
    .unwrap();
    let adapted_projections = adapted_decoder_layout
        .projections()
        .into_iter()
        .map(|ProjectionLayout { weights, .. }| match weights {
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                tensor_name,
                adaptation: ProjectionAdaptation::LowRank(low_rank_adaptation),
            }) => {
                let LowRankAdaptation {
                    down_tensor_name, ..
                } = low_rank_adaptation.as_ref();

                [tensor_name.as_str(), down_tensor_name.as_str()]
            }
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                tensor_name,
                adaptation: ProjectionAdaptation::Unadapted,
            }) => [tensor_name.as_str(), "unadapted"],
            ProjectionWeights::Fp8E4m3PerOutputChannel(Fp8E4m3ProjectionWeights {
                module_name,
                ..
            }) => [module_name.as_str(), "fp8_e4m3"],
            ProjectionWeights::Nvfp4(Nvfp4ProjectionWeights { module_name, .. }) => {
                [module_name.as_str(), "nvfp4"]
            }
        })
        .collect::<Vec<[&str; 2]>>();

    assert_eq!(
        adapted_projections.get(..9).unwrap(),
        [
            [
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "base_model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"
            ],
            [
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
                "base_model.model.layers.0.linear_attn.in_proj_z.lora_A.weight"
            ],
            [
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
                "base_model.model.layers.0.linear_attn.in_proj_b.lora_A.weight"
            ],
            [
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                "base_model.model.layers.0.linear_attn.in_proj_a.lora_A.weight"
            ],
            [
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                "base_model.model.layers.0.linear_attn.out_proj.lora_A.weight"
            ],
            [
                "model.language_model.layers.0.mlp.gate_proj.weight",
                "base_model.model.layers.0.mlp.gate_proj.lora_A.weight"
            ],
            [
                "model.language_model.layers.0.mlp.up_proj.weight",
                "base_model.model.layers.0.mlp.up_proj.lora_A.weight"
            ],
            [
                "model.language_model.layers.0.mlp.down_proj.weight",
                "base_model.model.layers.0.mlp.down_proj.lora_A.weight"
            ],
            [
                "model.language_model.layers.1.linear_attn.in_proj_qkv.weight",
                "base_model.model.layers.1.linear_attn.in_proj_qkv.lora_A.weight"
            ],
        ]
    );
}
