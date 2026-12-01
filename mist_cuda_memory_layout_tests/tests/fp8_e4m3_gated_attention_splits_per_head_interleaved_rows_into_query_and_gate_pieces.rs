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
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;

#[test]
fn fp8_e4m3_gated_attention_splits_per_head_interleaved_rows_into_query_and_gate_pieces() {
    let tensor_name = "layers.3.self_attn.q_proj.weight";
    let rows = |first_rows: [u32; 2]| WeightUploadSource::TensorRows {
        tensor_name: tensor_name.to_owned(),
        row_width: NonZeroU32::new(64).unwrap(),
        row_ranges: first_rows
            .map(|first_row| RowRange {
                first_row,
                row_count: 32,
            })
            .to_vec(),
        device_format: DeviceWeightFormat::StoredBytes,
    };

    assert_eq!(
        tensor_row_sources(
            &CudaMemoryLayout::new(
                &tiny_fp8_qwen3_5_architecture()
                    .checked_decoder_layout()
                    .unwrap(),
                tiny_step_capacity(),
                tiny_token_granularity(),
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                tiny_cache_capacity(),
                0
            )
            .unwrap(),
            tensor_name
        ),
        [rows([0, 64]), rows([32, 96])]
    );
}
