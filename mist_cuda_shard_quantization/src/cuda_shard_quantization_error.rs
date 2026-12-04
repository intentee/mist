use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use mist_fp8_e4m3_channel_scales::fp8_e4m3_channel_scales_error::Fp8E4m3ChannelScalesError;
use mist_gptq::gptq_error::GptqError;
use mist_nvfp4_block_weight_scales::nvfp4_block_weight_scales_error::Nvfp4BlockWeightScalesError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_shard_writer::safetensors_shard_writer_error::SafetensorsShardWriterError;

use crate::calibration_statistic_widths::CalibrationStatisticWidths;

#[derive(Debug, Error)]
pub enum CudaShardQuantizationError {
    #[error("a calibration activation peaks at {maximum}, which is not a positive finite maximum")]
    ActivationMaximumNotPositiveFinite { maximum: f32 },
    #[error("the activation store cannot be advanced through a quantized layer")]
    ActivationStoreNotAdvanced(#[source] CudaSingleLayerStreamingError),
    #[error("the activation store cannot be gathered from the source embedding")]
    ActivationStoreNotGathered(#[source] CudaSingleLayerStreamingError),
    #[error("the KV page of the whole model cannot be sized for the activation store")]
    WholeModelKvPageNotSized(#[source] CudaSingleLayerStreamingError),
    #[error("the activation store cannot be released")]
    ActivationStoreNotReleased(#[source] CudaSingleLayerStreamingError),
    #[error(
        "the device budget of {memory_budget_bytes} bytes cannot hold the activation store, statistics and GPTQ workspace"
    )]
    BudgetCannotHoldCalibration { memory_budget_bytes: u64 },
    #[error("the calibration requests cannot be laid out as activation store rows")]
    CalibrationRequestsNotStored(#[source] CudaSingleLayerStreamingError),
    #[error("the FP8 E4M3 scales of a projection cannot be computed")]
    Fp8E4m3WeightScalesNotComputed(#[source] Fp8E4m3ChannelScalesError),
    #[error("the GPTQ problem of a projection input cannot be posed")]
    GptqProblemNotPosed(#[source] GptqError),
    #[error("the GPTQ workspace cannot be reserved")]
    GptqWorkspaceNotReserved(#[source] CudaGptqError),
    #[error("the GPTQ workspace cannot be released")]
    GptqWorkspaceNotReleased(#[source] CudaGptqError),
    #[error("the Hessian of a projection input cannot be factored")]
    HessianNotFactored(#[source] CudaGptqError),
    #[error("the Hessian of a projection input cannot be rounded to f32")]
    HessianNotConvertedToFloats(#[source] CudaGptqError),
    #[error("the quantization is interrupted before layer {layer_index}")]
    Interrupted { layer_index: usize },
    #[error("an input width does not fit usize")]
    InputWidthExceedsUsize(#[source] TryFromIntError),
    #[error("the KV-cache scale cannot be computed")]
    KvCacheScaleNotComputed(#[source] Fp8E4m3ChannelScalesError),
    #[error("the plan quantizes no projection")]
    NoProjectionToQuantize,
    #[error("the NVFP4 scales of a projection cannot be computed")]
    Nvfp4WeightScalesNotComputed(#[source] Nvfp4BlockWeightScalesError),
    #[error("the output checkpoint does not validate against the target architecture")]
    OutputCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("a projection cannot be quantized on the device")]
    ProjectionNotQuantized(#[source] CudaGptqError),
    #[error("the output shard cannot be created")]
    OutputShardNotCreated(#[source] SafetensorsShardWriterError),
    #[error("the output shard cannot be finished")]
    OutputShardNotFinished(#[source] SafetensorsShardWriterError),
    #[error("a planned source tensor is not in the source checkpoint")]
    SourceTensorNotLocated,
    #[error("a source tensor cannot be read")]
    SourceTensorNotRead(#[source] SafetensorsCheckpointError),
    #[error("the weights of a source tensor are not whole values of their dtype")]
    SourceWeightsNotDecodable,
    #[error("the calibration statistics pass through a source layer cannot be run")]
    StatisticsPassNotRun(#[source] CudaSingleLayerStreamingError),
    #[error("a calibration statistic is not whole f32 values")]
    StatisticsNotDecodable,
    #[error("the calibration statistics of {widths:?} do not fit usize bytes")]
    StatisticsByteCountOverflow { widths: CalibrationStatisticWidths },
    #[error("the device cannot allocate the calibration statistics")]
    StatisticsNotAllocated(#[source] CudaDriverError),
    #[error("the device does not free the calibration statistics")]
    StatisticsNotFreed(#[source] CudaDriverError),
    #[error("the device cannot read the calibration statistics")]
    StatisticsNotRead(#[source] CudaDriverError),
    #[error("the device cannot zero the calibration statistics")]
    StatisticsNotZeroed(#[source] CudaDriverError),
    #[error("a KV-cache scale tensor is not planned in the output shard")]
    TargetTensorNotPlanned,
    #[error("a tensor cannot be written into the output shard")]
    TensorNotWritten(#[source] SafetensorsShardWriterError),
    #[error("the weights of a projection cannot be laid out by act-order position")]
    WeightsNotPermuted(#[source] GptqError),
}
