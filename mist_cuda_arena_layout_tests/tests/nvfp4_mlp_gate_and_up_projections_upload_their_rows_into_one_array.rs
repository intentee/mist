use std::num::NonZeroU32;

use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_arena_layout::row_range::RowRange;
use mist_cuda_arena_layout::tensor_row_ranges::TensorRowRanges;
use mist_cuda_arena_layout::weight_upload::WeightUpload;
use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout_fixtures::tiny_nvfp4_decoder::tiny_nvfp4_decoder;

#[test]
fn nvfp4_mlp_gate_and_up_projections_upload_their_rows_into_one_array() {
    let layout = CudaMemoryLayout::new(
        &tiny_nvfp4_decoder()
            .decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();
    let gate_and_up_rows =
        |parameter_name: &str, row_width: u32| WeightUploadSource::ConcatenatedTensorRows {
            tensor_row_ranges: ["gate_proj", "up_proj"]
                .map(|module| TensorRowRanges {
                    tensor_name: format!(
                        "model.language_model.layers.0.mlp.{module}.{parameter_name}"
                    ),
                    row_ranges: vec![RowRange {
                        first_row: 0,
                        row_count: 256,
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
            uploaded_byte_counts(gate_and_up_rows("weight_packed", 64)),
            uploaded_byte_counts(gate_and_up_rows("weight_scale", 8)),
        ],
        [vec![512 * 64], vec![512 * 8]]
    );
}
