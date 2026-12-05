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
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;

#[test]
fn nvfp4_mlp_gate_and_up_projections_upload_their_rows_into_one_array() {
    let layout = CudaMemoryLayout::new(
        &tiny_nvfp4_qwen3_5_architecture()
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
    let gate_and_up_rows =
        |parameter_name: &str, row_width: u32| WeightUploadSource::ConcatenatedTensorRows {
            tensor_row_ranges: ["gate_proj", "up_proj"]
                .map(|module| TensorRowRanges {
                    tensor_name: format!("layers.0.mlp.{module}.{parameter_name}"),
                    row_ranges: vec![RowRange {
                        first_row: 0,
                        row_count: 64,
                    }],
                })
                .to_vec(),
            row_width: NonZeroU32::new(row_width).unwrap(),
            device_format: DeviceWeightFormat::StoredBytes,
        };
    let uploaded_byte_counts = |source: WeightUploadSource| -> Vec<usize> {
        layout
            .weight_uploads
            .iter()
            .filter(
                |WeightUpload {
                     source: uploaded, ..
                 }| *uploaded == source,
            )
            .map(|WeightUpload { region, .. }| region.byte_count)
            .collect()
    };

    assert_eq!(
        [
            uploaded_byte_counts(gate_and_up_rows("weight_packed", 32)),
            uploaded_byte_counts(gate_and_up_rows("weight_scale", 4)),
        ],
        [vec![128 * 32], vec![128 * 4]]
    );
}
