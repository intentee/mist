use std::slice;
use std::sync::atomic::AtomicBool;

use mist_cuda_shard_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_shard_quantization_tests::tiny_evaluation_requests::tiny_evaluation_requests;
use mist_cuda_shard_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_shard_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_shard_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;
use mist_cuda_single_layer_streaming_tests::tiny_streamed_readouts::tiny_streamed_readouts_of_checkpoint;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn evaluation_rows_advanced_beside_calibration_read_out_the_same_as_streaming_the_written_checkpoint()
 {
    let evaluation_requests = tiny_evaluation_requests();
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
        &target
            .architecture
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .tensor_schemas,
        slice::from_ref(&shard.path),
    )
    .unwrap();

    assert_eq!(
        shard
            .evaluation_readouts
            .quantized_readout_vectors_of_each_request,
        tiny_streamed_readouts_of_checkpoint(&target.architecture, &written, &evaluation_requests)
            .unwrap()
            .readout_vectors_of_each_request
    );
}
