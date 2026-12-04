use std::sync::atomic::AtomicBool;

use mist_cuda_shard_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_shard_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_shard_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_shard_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;
use mist_cuda_single_layer_streaming_tests::tiny_streamed_readouts::tiny_streamed_readouts_of_checkpoint;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn evaluation_rows_advanced_beside_calibration_read_out_the_same_as_streaming_the_written_checkpoint()
 {
    let evaluation_requests = vec![DecisionRowsRequest {
        shared_prefix_token_ids: (0..21_u32)
            .map(|position| (position * 5 + 2) % 32)
            .collect(),
        first_row: DecisionRow {
            suffix_token_ids: vec![17, 18, 19, 20],
            readout: DecisionRowReadout::FinalHiddenStates {
                row_token_offsets: vec![21, 24],
            },
        },
        later_rows: vec![DecisionRow {
            suffix_token_ids: vec![25, 26],
            readout: DecisionRowReadout::FinalHiddenStates {
                row_token_offsets: vec![22],
            },
        }],
    }];
    let target = TinyQuantizationTarget::default();
    let shard = TinyQuantizedShard::quantized(
        &TinyQuantizationSource::written().unwrap(),
        &target,
        &tiny_calibration_requests(),
        &evaluation_requests,
        &AtomicBool::new(false),
    )
    .unwrap();
    let written = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &target.architecture,
        std::slice::from_ref(&shard.path),
    )
    .unwrap();

    assert_eq!(
        shard.candidate_readout_vectors_of_each_evaluation_request,
        tiny_streamed_readouts_of_checkpoint(
            &target.architecture,
            &written,
            &evaluation_requests,
            &AtomicBool::new(false),
        )
        .unwrap()
        .readout_vectors_of_each_request
    );
}
