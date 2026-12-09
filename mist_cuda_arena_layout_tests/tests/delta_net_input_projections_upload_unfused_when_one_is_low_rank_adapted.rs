use std::num::NonZeroU32;

use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_arena_layout::row_range::RowRange;
use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_arena_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_lora_adapter_declaration::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;

#[test]
fn delta_net_input_projections_upload_unfused_when_one_is_low_rank_adapted() {
    let lora_adapter_layout =
        LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype);
    let adapted_layout = tiny_qwen3_5_architecture()
        .adapted_decoder_layout_and_tensor_schemas(&|layer_index, tensor| {
            if layer_index == 0 && tensor == Qwen3_5LayerTensor::LinearAttnInProjQkv {
                ProjectionAdaptation::LowRank(Box::new(
                    lora_adapter_layout
                        .low_rank_adaptation_of_module("layers.0.linear_attn.in_proj_qkv"),
                ))
            } else {
                ProjectionAdaptation::Unadapted
            }
        })
        .unwrap()
        .decoder_layout;
    let layout = CudaMemoryLayout::new(
        &adapted_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();
    let whole_tensor = |tensor_name: &str, row_count: u32| {
        let tensor_name = format!("model.language_model.layers.0.linear_attn.{tensor_name}.weight");

        [
            tensor_row_sources(&layout, &tensor_name),
            vec![WeightUploadSource::TensorRows {
                tensor_name,
                row_width: NonZeroU32::new(8).unwrap(),
                row_ranges: vec![RowRange {
                    first_row: 0,
                    row_count,
                }],
                device_format: DeviceWeightFormat::Bf16,
            }],
        ]
    };

    assert_eq!(
        [
            whole_tensor("in_proj_qkv", 16),
            whole_tensor("in_proj_z", 8)
        ]
        .map(|[uploaded, expected]| uploaded == expected),
        [true, true]
    );
}
