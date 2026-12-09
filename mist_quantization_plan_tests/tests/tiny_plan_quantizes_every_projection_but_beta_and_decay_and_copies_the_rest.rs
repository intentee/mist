use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::kv_cache_scales::KvCacheScales;
use mist_quantization_plan::projections_reading_one_input::ProjectionsReadingOneInput;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantized_projection::QuantizedProjection;
use mist_quantization_plan::quantized_projection_target::QuantizedProjectionTarget;
use mist_quantization_plan_tests::tiny_unquantized_qwen3_5_architecture::tiny_unquantized_qwen3_5_architecture;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_token_mixer_layout::HybridTokenMixerLayout;

fn target_formats(
    ProjectionsReadingOneInput { projections, .. }: &ProjectionsReadingOneInput,
) -> Vec<&'static str> {
    projections
        .iter()
        .map(|QuantizedProjection { target, .. }| match target {
            QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(_) => "fp8",
            QuantizedProjectionTarget::Nvfp4(_) => "nvfp4",
        })
        .collect()
}

#[test]
fn tiny_plan_quantizes_every_projection_but_beta_and_decay_and_copies_the_rest() {
    let source = tiny_unquantized_qwen3_5_architecture();
    let plan =
        QuantizationPlan::of_architectures(&source, &tiny_fp8_qwen3_5_architecture()).unwrap();
    let beta_and_decay_names =
        match source
            .decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout
            .layers
        {
            DecoderStackLayout::Hybrid(HybridStackLayout { layers, .. }) => layers
                .first()
                .and_then(|DecoderLayerLayout { token_mixer, .. }| match token_mixer {
                    HybridTokenMixerLayout::GatedDeltaNet(delta_net) => Some([
                        delta_net
                            .beta_projection
                            .weights
                            .checkpoint_name()
                            .to_owned(),
                        delta_net
                            .decay_projection
                            .weights
                            .checkpoint_name()
                            .to_owned(),
                    ]),
                    HybridTokenMixerLayout::GatedFullAttention(_) => None,
                }),
            DecoderStackLayout::FullAttention(_) => None,
        }
        .unwrap();
    let copied_names: Vec<&str> = plan
        .copied_tensors
        .iter()
        .map(|TensorSchemaEntry { name, .. }| name.as_str())
        .collect();

    assert_eq!(
        (
            plan.layers
                .iter()
                .map(|layer| {
                    [
                        target_formats(&layer.token_mixer_input),
                        target_formats(&layer.token_mixer_output_projection_input),
                        target_formats(&layer.gate_and_up_projection_input),
                        target_formats(&layer.down_projection_input),
                    ]
                })
                .collect::<Vec<_>>(),
            plan.layers
                .iter()
                .map(|layer| matches!(layer.kv_cache_scales, KvCacheScales::Static { .. }))
                .collect::<Vec<bool>>(),
            beta_and_decay_names.map(|name| copied_names.contains(&name.as_str()))
        ),
        (
            vec![
                [
                    vec!["fp8", "fp8"],
                    vec!["fp8"],
                    vec!["nvfp4", "nvfp4"],
                    vec!["nvfp4"]
                ],
                [
                    vec!["fp8", "fp8"],
                    vec!["fp8"],
                    vec!["nvfp4", "nvfp4"],
                    vec!["nvfp4"]
                ],
                [
                    vec!["fp8", "fp8"],
                    vec!["fp8"],
                    vec!["fp8", "fp8"],
                    vec!["fp8"]
                ],
                [
                    vec!["fp8", "fp8", "fp8"],
                    vec!["fp8"],
                    vec!["fp8", "fp8"],
                    vec!["fp8"]
                ],
            ],
            vec![false, false, false, true],
            [true, true]
        )
    );
}
