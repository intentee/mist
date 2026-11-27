use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_tokens_per_kv_page::tiny_tokens_per_kv_page;

#[test]
fn gated_attention_query_and_gate_rows_interleave_per_head() {
    let tensor_name = "model.language_model.layers.3.self_attn.q_proj.weight";
    let rows = |first_rows: [u32; 2]| WeightUploadSource::TensorRows {
        tensor_name: tensor_name.to_owned(),
        row_width: NonZeroU32::new(8).unwrap(),
        row_ranges: first_rows
            .map(|first_row| RowRange {
                first_row,
                row_count: 4,
            })
            .to_vec(),
        device_format: DeviceWeightFormat::Bf16,
    };

    assert_eq!(
        tensor_row_sources(
            &CudaMemoryLayout::new(
                &tiny_qwen3_5_decoder_layout().unwrap(),
                tiny_step_capacity(),
                tiny_tokens_per_kv_page(),
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                tiny_cache_capacity(),
                0
            )
            .unwrap(),
            tensor_name
        ),
        [rows([0, 8]), rows([4, 12])]
    );
}
