use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::tensor_row_ranges::TensorRowRanges;
use mist_cuda_memory_layout::weight_upload::WeightUpload;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;

#[test]
fn delta_net_beta_and_decay_projections_upload_into_one_region_when_the_other_input_projections_are_fp8_e4m3()
 {
    let layout = CudaMemoryLayout::new(
        &tiny_fp8_qwen3_5_architecture()
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();
    let all_rows = |tensor_name: &str| TensorRowRanges {
        tensor_name: format!("layers.0.linear_attn.{tensor_name}.weight"),
        row_ranges: vec![RowRange {
            first_row: 0,
            row_count: 2,
        }],
    };
    let fused_beta_and_decay_projections = WeightUploadSource::ConcatenatedTensorRows {
        tensor_row_ranges: vec![all_rows("in_proj_b"), all_rows("in_proj_a")],
        row_width: NonZeroU32::new(64).unwrap(),
        device_format: DeviceWeightFormat::Bf16,
    };

    assert_eq!(
        layout
            .weight_uploads
            .iter()
            .filter(|WeightUpload { source, .. }| *source == fused_beta_and_decay_projections)
            .map(|WeightUpload { region, .. }| region.byte_count)
            .collect::<Vec<usize>>(),
        [4 * 64 * 2]
    );
}
