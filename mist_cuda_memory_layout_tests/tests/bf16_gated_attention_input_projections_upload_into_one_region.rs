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
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;

#[test]
fn bf16_gated_attention_input_projections_upload_into_one_region() {
    let layout = CudaMemoryLayout::new(
        &tiny_qwen3_5_decoder_layout().unwrap(),
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();
    let rows = |tensor_name: &str, first_rows: &[u32], row_count: u32| TensorRowRanges {
        tensor_name: format!("model.language_model.layers.3.self_attn.{tensor_name}.weight"),
        row_ranges: first_rows
            .iter()
            .map(|&first_row| RowRange {
                first_row,
                row_count,
            })
            .collect(),
    };
    let fused_input_projections = WeightUploadSource::ConcatenatedTensorRows {
        tensor_row_ranges: vec![
            rows("q_proj", &[0, 8], 4),
            rows("q_proj", &[4, 12], 4),
            rows("k_proj", &[0], 4),
            rows("v_proj", &[0], 4),
        ],
        row_width: NonZeroU32::new(8).unwrap(),
        device_format: DeviceWeightFormat::Bf16,
    };

    assert_eq!(
        layout
            .weight_uploads
            .iter()
            .filter(|WeightUpload { source, .. }| *source == fused_input_projections)
            .map(|WeightUpload { region, .. }| region.byte_count)
            .collect::<Vec<usize>>(),
        [24 * 8 * 2]
    );
}
