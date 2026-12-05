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
fn fp8_e4m3_gated_attention_input_projections_upload_into_one_region() {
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
    let fused_rows = |parameter_name: &str, row_width: u32, device_format: DeviceWeightFormat| {
        let rows = |tensor_name: &str, first_rows: &[u32]| TensorRowRanges {
            tensor_name: format!("layers.3.self_attn.{tensor_name}.{parameter_name}"),
            row_ranges: first_rows
                .iter()
                .map(|&first_row| RowRange {
                    first_row,
                    row_count: 32,
                })
                .collect(),
        };

        WeightUploadSource::ConcatenatedTensorRows {
            tensor_row_ranges: vec![
                rows("q_proj", &[0, 64]),
                rows("q_proj", &[32, 96]),
                rows("k_proj", &[0]),
                rows("v_proj", &[0]),
            ],
            row_width: NonZeroU32::new(row_width).unwrap(),
            device_format,
        }
    };
    let uploaded_byte_counts = |fused_source: &WeightUploadSource| {
        layout
            .weight_uploads
            .iter()
            .filter(|WeightUpload { source, .. }| source == fused_source)
            .map(|WeightUpload { region, .. }| region.byte_count)
            .collect::<Vec<usize>>()
    };

    assert_eq!(
        [
            uploaded_byte_counts(&fused_rows("weight", 64, DeviceWeightFormat::StoredBytes)),
            uploaded_byte_counts(&fused_rows("weight_scale", 1, DeviceWeightFormat::F32)),
        ],
        [vec![192 * 64], vec![192 * 4]]
    );
}
