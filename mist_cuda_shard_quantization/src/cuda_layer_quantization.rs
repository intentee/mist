use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use mist_backend_cuda::cuda_input_statistic_regions::CudaInputStatisticRegions;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_gptq::cuda_factored_hessian::CudaFactoredHessian;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_fp8_e4m3_channel_scales::fp8_e4m3_channel_scales::Fp8E4m3ChannelScales;
use mist_gptq::gptq_problem::GptqProblem;
use mist_nvfp4_block_weight_scales::nvfp4_block_weight_scales::Nvfp4BlockWeightScales;
use mist_nvfp4_token_quantization::nvfp4_global_quantization_scale::nvfp4_global_quantization_scale;
use mist_nvfp4_token_quantization::packed_e2m1_codes::packed_e2m1_codes;
use mist_quantization_plan::kv_cache_scales::KvCacheScales;
use mist_quantization_plan::layer_quantization_plan::LayerQuantizationPlan;
use mist_quantization_plan::projections_reading_one_input::ProjectionsReadingOneInput;
use mist_quantization_plan::quantized_projection::QuantizedProjection;
use mist_quantization_plan::quantized_projection_target::QuantizedProjectionTarget;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_shard_writer::safetensors_shard_writer::SafetensorsShardWriter;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

use crate::cuda_calibration_statistics::CudaCalibrationStatistics;
use crate::cuda_shard_quantization_error::CudaShardQuantizationError;

struct ProjectionsReadingOneInputWithStatistics<'layer> {
    quantization: &'layer ProjectionsReadingOneInput,
    statistics: CudaInputStatisticRegions,
}

pub struct CudaLayerQuantization<'layer> {
    pub kernels: &'layer CudaKernels,
    pub statistics: &'layer CudaCalibrationStatistics,
    pub source_tensors: &'layer BTreeMap<String, LocatedTensor>,
    pub target_entries: &'layer BTreeMap<String, TensorSchemaEntry>,
}

impl CudaLayerQuantization<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationError`] of statistics, source weights or scales that cannot be read or computed, of a Hessian the device cannot factor, or of a tensor the shard does not take.
    pub fn quantize(
        &self,
        LayerQuantizationPlan {
            token_mixer_input,
            token_mixer_output_projection_input,
            gate_and_up_projection_input,
            down_projection_input,
            kv_cache_scales,
            ..
        }: &LayerQuantizationPlan,
        gptq: &mut CudaGptqWorkspace,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<(), CudaShardQuantizationError> {
        let regions = &self.statistics.regions;

        [
            ProjectionsReadingOneInputWithStatistics {
                quantization: token_mixer_input,
                statistics: regions.token_mixer_input,
            },
            ProjectionsReadingOneInputWithStatistics {
                quantization: token_mixer_output_projection_input,
                statistics: regions.token_mixer_output_projection_input,
            },
            ProjectionsReadingOneInputWithStatistics {
                quantization: gate_and_up_projection_input,
                statistics: regions.gate_and_up_projection_input,
            },
            ProjectionsReadingOneInputWithStatistics {
                quantization: down_projection_input,
                statistics: regions.down_projection_input,
            },
        ]
        .iter()
        .try_for_each(|input| self.quantize_projections_reading_one_input(input, gptq, writer))
        .and_then(|()| match kv_cache_scales {
            KvCacheScales::Absent => Ok(()),
            KvCacheScales::Static {
                key_scale_tensor_name,
                value_scale_tensor_name,
            } => self
                .kv_cache_scale(key_scale_tensor_name, &regions.key_absolute_maximum, writer)
                .and_then(|()| {
                    self.kv_cache_scale(
                        value_scale_tensor_name,
                        &regions.value_absolute_maximum,
                        writer,
                    )
                }),
        })
    }

    fn kv_cache_scale(
        &self,
        tensor_name: &str,
        maximum: &CudaDeviceRegion,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<(), CudaShardQuantizationError> {
        self.positive_finite_maximum(maximum)
            .and_then(|maximum| {
                Fp8E4m3ChannelScales::of_rows(&[maximum], NonZeroUsize::MIN)
                    .map_err(CudaShardQuantizationError::KvCacheScaleNotComputed)
            })
            .and_then(|scales| {
                self.target_entries
                    .get(tensor_name)
                    .ok_or(CudaShardQuantizationError::TargetTensorNotPlanned)
                    .map(|TensorSchemaEntry { dtype, .. }| {
                        dtype.encode_from_f32(scales.grid().group_scales)
                    })
            })
            .and_then(|bytes| Self::write_tensor(writer, tensor_name, &bytes))
    }

    fn positive_finite_maximum(
        &self,
        maximum: &CudaDeviceRegion,
    ) -> Result<f32, CudaShardQuantizationError> {
        CudaCalibrationStatistics::downloaded_maximum(self.kernels.device(), maximum).and_then(
            |maximum| {
                (maximum.is_finite() && maximum > 0.0)
                    .then_some(maximum)
                    .ok_or(
                        CudaShardQuantizationError::ActivationMaximumNotPositiveFinite { maximum },
                    )
            },
        )
    }

    fn quantize_projections_reading_one_input(
        &self,
        ProjectionsReadingOneInputWithStatistics {
            quantization:
                ProjectionsReadingOneInput {
                    input_width,
                    projections,
                },
            statistics,
        }: &ProjectionsReadingOneInputWithStatistics<'_>,
        gptq: &mut CudaGptqWorkspace,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<(), CudaShardQuantizationError> {
        projections.first().map_or(Ok(()), |_| {
            NonZeroUsize::try_from(*input_width)
                .map_err(CudaShardQuantizationError::InputWidthExceedsUsize)
                .and_then(|column_count| {
                    gptq.f32_hessian_upper_triangle(self.kernels, &statistics.gram, *input_width)
                        .map_err(CudaShardQuantizationError::HessianNotConvertedToFloats)
                        .and_then(|gram| {
                            GptqProblem::of_upper_triangle_of_square_hessian(&gram, column_count)
                                .map_err(CudaShardQuantizationError::GptqProblemNotPosed)
                        })
                })
                .and_then(|problem| {
                    gptq.factored(self.kernels, &problem)
                        .map_err(CudaShardQuantizationError::HessianNotFactored)
                        .and_then(|factored| {
                            projections.iter().try_for_each(|projection| {
                                self.quantized_projection(
                                    &factored, &problem, projection, statistics, writer,
                                )
                            })
                        })
                })
        })
    }

    fn quantized_projection(
        &self,
        factored: &CudaFactoredHessian<'_>,
        problem: &GptqProblem,
        QuantizedProjection {
            source_weight_tensor_name: name,
            target,
            ..
        }: &QuantizedProjection,
        CudaInputStatisticRegions {
            absolute_maximum, ..
        }: &CudaInputStatisticRegions,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<(), CudaShardQuantizationError> {
        self.source_weights(name).and_then(|weights| {
            problem
                .position_major_weights(&weights)
                .map_err(CudaShardQuantizationError::WeightsNotPermuted)
                .and_then(|position_major_weights| {
                    let codes_of = |grid: &WeightQuantizationGrid<'_>| {
                        factored
                            .quantized_codes(&position_major_weights, grid)
                            .map_err(CudaShardQuantizationError::ProjectionNotQuantized)
                    };

                    match target {
                        QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(target) => {
                            Fp8E4m3ChannelScales::of_rows(&weights, problem.column_count)
                                .map_err(CudaShardQuantizationError::Fp8E4m3WeightScalesNotComputed)
                                .and_then(|scales| {
                                    codes_of(&scales.grid())
                                        .and_then(|codes| {
                                            Self::write_tensor(
                                                writer,
                                                &target.weight_tensor_name(),
                                                &codes,
                                            )
                                        })
                                        .and_then(|()| {
                                            Self::write_tensor(
                                                writer,
                                                &target.weight_scale_tensor_name(),
                                                &scales.scale_bytes(),
                                            )
                                        })
                                })
                        }
                        QuantizedProjectionTarget::Nvfp4(target) => {
                            let input_global_scale_name = target.input_global_scale_tensor_name();

                            self.positive_finite_maximum(absolute_maximum)
                                .map(nvfp4_global_quantization_scale)
                                .and_then(|input_global_scale| {
                                    Nvfp4BlockWeightScales::of_rows(
                                        &weights,
                                        problem.column_count,
                                        target.weight_global_scale_form,
                                    )
                                    .map_err(
                                        CudaShardQuantizationError::Nvfp4WeightScalesNotComputed,
                                    )
                                    .and_then(|scales| {
                                        codes_of(&scales.grid())
                                            .and_then(|codes| {
                                                Self::write_tensor(
                                                    writer,
                                                    &target.packed_tensor_name(),
                                                    &packed_e2m1_codes(&codes),
                                                )
                                            })
                                            .and_then(|()| {
                                                Self::write_tensor(
                                                    writer,
                                                    &target.block_scale_tensor_name(),
                                                    scales.block_scale_codes(),
                                                )
                                            })
                                            .and_then(|()| {
                                                Self::write_tensor(
                                                    writer,
                                                    &target.global_scale_tensor_name(),
                                                    &scales.global_scale_bytes(),
                                                )
                                            })
                                            .and_then(|()| {
                                                Self::write_tensor(
                                                    writer,
                                                    &input_global_scale_name,
                                                    &F32Dtype
                                                        .encode_from_f32(&[input_global_scale]),
                                                )
                                            })
                                    })
                                })
                        }
                    }
                })
        })
    }

    fn source_weights(&self, name: &str) -> Result<Vec<f32>, CudaShardQuantizationError> {
        self.source_tensors
            .get(name)
            .ok_or(CudaShardQuantizationError::SourceTensorNotLocated)
            .and_then(|tensor| {
                tensor
                    .read_bytes()
                    .map_err(CudaShardQuantizationError::SourceTensorNotRead)
                    .and_then(|bytes| {
                        tensor
                            .schema_entry
                            .dtype
                            .decode_to_f32(&bytes)
                            .ok_or(CudaShardQuantizationError::SourceWeightsNotDecodable)
                    })
            })
    }

    fn write_tensor(
        writer: &mut SafetensorsShardWriter,
        name: &str,
        bytes: &[u8],
    ) -> Result<(), CudaShardQuantizationError> {
        writer
            .write_tensor(name, bytes)
            .map_err(CudaShardQuantizationError::TensorNotWritten)
    }
}
