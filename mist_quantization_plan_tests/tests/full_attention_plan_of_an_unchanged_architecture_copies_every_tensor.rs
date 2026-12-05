use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;
use mist_quantization_plan::kv_cache_scales::KvCacheScales;
use mist_quantization_plan::layer_quantization_plan::LayerQuantizationPlan;
use mist_quantization_plan::projections_reading_one_input::ProjectionsReadingOneInput;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

fn tensor_names(entries: &[TensorSchemaEntry]) -> Vec<&str> {
    entries
        .iter()
        .map(|TensorSchemaEntry { name, .. }| name.as_str())
        .collect()
}

#[test]
fn full_attention_plan_of_an_unchanged_architecture_copies_every_tensor() {
    let architecture = tiny_qwen3_architecture();
    let QuantizationPlan {
        layers,
        copied_tensors,
        ..
    } = QuantizationPlan::of_architectures(&architecture, &architecture).unwrap();
    let quantizes_nothing =
        |ProjectionsReadingOneInput { projections, .. }: &ProjectionsReadingOneInput| {
            projections.is_empty()
        };

    assert!(
        !layers.is_empty()
            && layers.iter().all(
                |LayerQuantizationPlan {
                     token_mixer_input,
                     token_mixer_output_projection_input,
                     gate_and_up_projection_input,
                     down_projection_input,
                     kv_cache_scales,
                     ..
                 }| {
                    [
                        token_mixer_input,
                        token_mixer_output_projection_input,
                        gate_and_up_projection_input,
                        down_projection_input,
                    ]
                    .into_iter()
                    .all(quantizes_nothing)
                        && matches!(kv_cache_scales, KvCacheScales::Absent)
                },
            )
            && tensor_names(&copied_tensors)
                == tensor_names(
                    &architecture
                        .checked_decoder_layout_and_tensor_schemas()
                        .unwrap()
                        .tensor_schemas
                        .consumed
                        .entries
                )
    );
}
