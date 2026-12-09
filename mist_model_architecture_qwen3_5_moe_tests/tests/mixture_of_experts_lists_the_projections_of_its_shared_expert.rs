use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_mixture_of_experts::Qwen3_5MixtureOfExperts;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;

#[test]
fn mixture_of_experts_lists_the_projections_of_its_shared_expert() {
    let decoder_layout = Qwen3_5Architecture {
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
    .decoder_layout;

    assert!(matches!(
        &decoder_layout.layers,
        DecoderStackLayout::Hybrid(HybridStackLayout { layers, .. })
            if layers.first().map(|DecoderLayerLayout { mlp, .. }| {
                mlp.projections()
                    .iter()
                    .map(|ProjectionLayout { weights, .. }| weights.checkpoint_name().to_owned())
                    .collect::<Vec<String>>()
            }) == Some(vec![
                "layers.0.mlp.shared_expert.gate_proj.weight".to_owned(),
                "layers.0.mlp.shared_expert.up_proj.weight".to_owned(),
                "layers.0.mlp.shared_expert.down_proj.weight".to_owned(),
            ])
    ));
}
