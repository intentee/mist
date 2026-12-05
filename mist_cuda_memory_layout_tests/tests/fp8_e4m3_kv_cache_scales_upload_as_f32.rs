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
fn fp8_e4m3_kv_cache_scales_upload_as_f32() {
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
    let scale_tensor_names = ["layers.3.self_attn.k_scale", "layers.3.self_attn.v_scale"];

    assert_eq!(
        scale_tensor_names.map(|tensor_name| tensor_row_sources(&layout, tensor_name)),
        scale_tensor_names.map(|tensor_name| {
            vec![WeightUploadSource::TensorRows {
                tensor_name: tensor_name.to_owned(),
                row_width: NonZeroU32::MIN,
                row_ranges: vec![RowRange {
                    first_row: 0,
                    row_count: 1,
                }],
                device_format: DeviceWeightFormat::F32,
            }]
        })
    );
}
