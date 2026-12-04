use std::num::NonZeroU32;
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
    #[error("the activation store cannot be advanced through the quantized layer")]
    ActivationStoreNotAdvanced(#[source] CudaSingleLayerStreamingError),
    #[error("the activation store cannot be gathered from the source embedding")]
    ActivationStoreNotGathered(#[source] CudaSingleLayerStreamingError),
    #[error("the activation store cannot be released")]
    ActivationStoreNotReleased(#[source] CudaSingleLayerStreamingError),
    #[error(
        "the device budget of {memory_budget_bytes} bytes cannot hold the activation store, statistics and GPTQ workspace"
    )]
    BudgetCannotHoldCalibration { memory_budget_bytes: u64 },
    #[error("the calibration requests cannot be laid out as activation store rows")]
    CalibrationRequestsNotStored(#[source] CudaSingleLayerStreamingError),
    #[error("the GPTQ codes of the projection cannot be computed on the device")]
    CodesNotComputed(#[source] CudaGptqError),
    #[error("the embedding of the source checkpoint cannot be located")]
    EmbeddingNotLocated(#[source] SafetensorsCheckpointError),
    #[error("the FP8 E4M3 scales of the projection cannot be computed")]
    Fp8E4m3WeightScalesNotComputed(#[source] Fp8E4m3ChannelScalesError),
    #[error("the GPTQ problem of the input cannot be posed")]
    GptqProblemNotPosed(#[source] GptqError),
    #[error("the GPTQ workspace cannot be reserved")]
    GptqWorkspaceNotReserved(#[source] CudaGptqError),
    #[error("the GPTQ workspace cannot be released")]
    GptqWorkspaceNotReleased(#[source] CudaGptqError),
    #[error("the Hessian of the input cannot be factored")]
    HessianNotFactored(#[source] CudaGptqError),
    #[error("the Hessian of the input cannot be rounded to f32")]
    HessianNotConvertedToFloats(#[source] CudaGptqError),
    #[error("the input peaks at {maximum}, which is not a positive finite maximum")]
    InputActivationMaximumNotPositiveFinite { maximum: f32 },
    #[error("the projections {source_weight_tensor_names:?} reading one input cannot be quantized")]
    ProjectionsReadingOneInputNotQuantized {
        source_weight_tensor_names: Vec<String>,
        #[source]
        source: Box<Self>,
    },
    #[error("the input width does not fit usize")]
    InputWidthExceedsUsize(#[source] TryFromIntError),
    #[error("the quantization is interrupted before layer {layer_index}")]
    Interrupted { layer_index: usize },
    #[error("the keys peak at {maximum}, which is not a positive finite maximum")]
    KeyActivationMaximumNotPositiveFinite { maximum: f32 },
    #[error("layer {layer_index} cannot be quantized")]
    LayerNotQuantized {
        layer_index: usize,
        #[source]
        source: Box<Self>,
    },
    #[error("the plan quantizes no projection")]
    NoProjectionToQuantize,
    #[error("{input_width} input columns are not whole NVFP4 blocks")]
    Nvfp4ColumnsNotWholeBlocks { input_width: NonZeroU32 },
    #[error("the NVFP4 scales of the projection cannot be computed")]
    Nvfp4WeightScalesNotComputed(#[source] Nvfp4BlockWeightScalesError),
    #[error("the output checkpoint does not validate against the target architecture")]
    OutputCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the output shard cannot be created")]
    OutputShardNotCreated(#[source] SafetensorsShardWriterError),
    #[error("the output shard cannot be finished")]
    OutputShardNotFinished(#[source] SafetensorsShardWriterError),
    #[error(
        "the GPTQ workspace of a {output_width} x {input_width} projection does not fit usize elements"
    )]
    ProjectionWorkspaceExceedsUsize {
        output_width: NonZeroU32,
        input_width: NonZeroU32,
    },
    #[error("projection {source_weight_tensor_name} cannot be quantized")]
    ProjectionNotQuantized {
        source_weight_tensor_name: String,
        #[source]
        source: Box<Self>,
    },
    #[error("the KV page of the whole source model cannot be sized for the activation store")]
    SourceKvPageNotSized(#[source] CudaSingleLayerStreamingError),
    #[error("a source tensor of the plan cannot be located in the source checkpoint")]
    SourceTensorNotLocated(#[source] SafetensorsCheckpointError),
    #[error("a source tensor cannot be read")]
    SourceTensorNotRead(#[source] SafetensorsCheckpointError),
    #[error("the weights of the source tensor are not whole values of their dtype")]
    SourceWeightsNotDecodable,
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
    #[error("the calibration statistics pass through the source layer cannot be run")]
    StatisticsPassNotRun(#[source] CudaSingleLayerStreamingError),
    #[error("the KV page of the whole target model cannot be sized for the activation store")]
    TargetKvPageNotSized(#[source] CudaSingleLayerStreamingError),
    #[error("a tensor cannot be written into the output shard")]
    TensorNotWritten(#[source] SafetensorsShardWriterError),
    #[error("the values peak at {maximum}, which is not a positive finite maximum")]
    ValueActivationMaximumNotPositiveFinite { maximum: f32 },
    #[error("the weights of the projection cannot be laid out by act-order position")]
    WeightsNotPermuted(#[source] GptqError),
}
