use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_tokens_per_kv_page::tiny_tokens_per_kv_page;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn low_rank_adapted_projection_uploads_its_down_factor_once_and_its_up_factor_per_piece() {
    let lora_adapter_layout =
        LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype);
    let adapted_layout = tiny_qwen3_5_architecture()
        .checked_adapted_decoder_layout(&|layer_index, tensor| {
            if layer_index == 0 && tensor == Qwen3_5LayerTensor::LinearAttnInProjQkv {
                ProjectionAdaptation::LowRank(Box::new(
                    lora_adapter_layout
                        .low_rank_adaptation_of_module("layers.0.linear_attn.in_proj_qkv"),
                ))
            } else {
                ProjectionAdaptation::Unadapted
            }
        })
        .unwrap();
    let layout = CudaMemoryLayout::new(
        &adapted_layout,
        tiny_step_capacity(),
        tiny_tokens_per_kv_page(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();
    let rows = |tensor_name: &str, row_width: u32, row_ranges: [[u32; 2]; 1]| {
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
    let down = "layers.0.linear_attn.in_proj_qkv.lora_A.weight";
    let up = "layers.0.linear_attn.in_proj_qkv.lora_B.weight";

    assert_eq!(
        [
            tensor_row_sources(&layout, down),
            tensor_row_sources(&layout, up)
        ],
        [
            vec![rows(down, 8, [[0, 2]])],
            [[0, 4], [4, 4], [8, 8]]
                .map(|range| rows(up, 2, [range]))
                .to_vec(),
        ]
    );
}
