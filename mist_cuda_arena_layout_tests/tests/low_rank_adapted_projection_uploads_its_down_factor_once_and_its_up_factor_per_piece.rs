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
fn low_rank_adapted_projection_uploads_its_down_factor_once_and_its_up_factor_per_piece() {
    let lora_adapter_layout =
        LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype);
    let adapted_layout = tiny_qwen3_5_architecture()
        .adapted_decoder_layout_and_tensor_schemas(&|layer_index, tensor| {
            if layer_index == 3 && tensor == Qwen3_5LayerTensor::SelfAttnQProj {
                ProjectionAdaptation::LowRank(Box::new(
                    lora_adapter_layout.low_rank_adaptation_of_module("layers.3.self_attn.q_proj"),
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
    let rows = |tensor_name: &str, row_width: u32, row_ranges: &[[u32; 2]]| {
        WeightUploadSource::TensorRows {
            tensor_name: tensor_name.to_owned(),
            row_width: NonZeroU32::new(row_width).unwrap(),
            row_ranges: row_ranges
                .iter()
                .map(|&[first_row, row_count]| RowRange {
                    first_row,
                    row_count,
                })
                .collect(),
            device_format: DeviceWeightFormat::F32,
        }
    };
    let down = "layers.3.self_attn.q_proj.lora_A.weight";
    let up = "layers.3.self_attn.q_proj.lora_B.weight";

    assert_eq!(
        [
            tensor_row_sources(&layout, down),
            tensor_row_sources(&layout, up)
        ],
        [
            vec![rows(down, 8, &[[0, 2]])],
            vec![
                rows(up, 2, &[[0, 4], [8, 4]]),
                rows(up, 2, &[[4, 4], [12, 4]]),
            ],
        ]
    );
}
