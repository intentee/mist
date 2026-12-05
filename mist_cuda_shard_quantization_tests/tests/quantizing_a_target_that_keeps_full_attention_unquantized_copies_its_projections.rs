use std::sync::atomic::AtomicBool;

use mist_cuda_shard_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_shard_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_shard_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_shard_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;
use mist_decoder_layout::projection_format::ProjectionFormat;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_layer_stack::Qwen3_5LayerStack;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn quantizing_a_target_that_keeps_full_attention_unquantized_copies_its_projections() {
    let quantized_target = TinyQuantizationTarget::default().architecture;
    let target = TinyQuantizationTarget {
        architecture: Qwen3_5Architecture {
            checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                projection_formats: Qwen3_5ProjectionFormats {
                    full_attention: ProjectionFormat::Unquantized,
                    ..quantized_target.checkpoint_weight_dtypes.projection_formats
                },
                ..quantized_target.checkpoint_weight_dtypes
            },
            ..quantized_target
        },
    };
    let source = TinyQuantizationSource::written().unwrap();
    let shard = TinyQuantizedShard::quantized(
        &source,
        &target,
        &tiny_calibration_requests(),
        &[],
        &AtomicBool::new(false),
    )
    .unwrap();
    let full_attention_query_projection = Qwen3_5TensorName::Layer {
        stack: Qwen3_5LayerStack::LanguageModel,
        layer_index: 3,
        tensor: Qwen3_5LayerTensor::SelfAttnQProj,
    }
    .checkpoint_name(&target.architecture.checkpoint_layout);
    let written = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &target
            .architecture
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .tensor_schemas,
        std::slice::from_ref(&shard.path),
    )
    .unwrap();

    assert_eq!(
        written
            .tensor(&full_attention_query_projection)
            .unwrap()
            .read_bytes()
            .unwrap(),
        source
            .checkpoint
            .tensor(&full_attention_query_projection)
            .unwrap()
            .read_bytes()
            .unwrap()
    );
}
