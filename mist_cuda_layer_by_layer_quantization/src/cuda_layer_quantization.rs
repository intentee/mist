use std::num::NonZeroUsize;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_forward_pass_builder::cuda_projection_input_statistic_regions::CudaProjectionInputStatisticRegions;
use mist_cuda_gptq::cuda_factored_hessian::CudaFactoredHessian;
use mist_cuda_gptq::cuda_gptq_solver::CudaGptqSolver;
use mist_fp8_e4m3_channel_scales::fp8_e4m3_channel_scales::Fp8E4m3ChannelScales;
use mist_gptq_hessian_conditioning::act_order_column_major_weights::ActOrderColumnMajorWeights;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;
use mist_nvfp4_block_weight_scales::nvfp4_block_weight_scales::Nvfp4BlockWeightScales;
use mist_nvfp4_token_quantization::nvfp4_global_quantization_scale::nvfp4_global_quantization_scale;
use mist_nvfp4_token_quantization::packed_e2m1_codes::packed_e2m1_codes;
use mist_quantization_plan::kv_cache_scales::KvCacheScales;
use mist_quantization_plan::layer_quantization_plan::LayerQuantizationPlan;
use mist_quantization_plan::projections_reading_one_input::ProjectionsReadingOneInput;
use mist_quantization_plan::quantized_projection::QuantizedProjection;
use mist_quantization_plan::quantized_projection_target::QuantizedProjectionTarget;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_shard_writer::safetensors_shard_writer::SafetensorsShardWriter;
use mist_transformer_decoder_tensor_inventory::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_weight_quantization_grid::weight_rows::WeightRows;

use crate::cuda_calibration_statistics::CudaCalibrationStatistics;
use crate::cuda_shard_quantization_error::CudaShardQuantizationError;

struct ProjectionsReadingOneInputWithStatistics<'layer> {
    quantization: &'layer ProjectionsReadingOneInput,
    statistics: CudaProjectionInputStatisticRegions,
}

struct Fp8E4m3Projection<'plan> {
    source_weight_tensor_name: &'plan str,
    target: &'plan Fp8E4m3ProjectionWeights,
}

struct Nvfp4Projection<'plan> {
    source_weight_tensor_name: &'plan str,
    target: &'plan Nvfp4ProjectionWeights,
}

struct GptqProblemAndFactoredHessian<'input> {
    factored_hessian: &'input CudaFactoredHessian<'input>,
    problem: &'input GptqProblem,
}

struct SourceWeights {
    row_major: WeightRows,
    act_order_column_major: ActOrderColumnMajorWeights,
}

pub struct CudaLayerQuantization<'layer> {
    pub device: &'layer CudaDevice,
    pub statistics: &'layer CudaCalibrationStatistics,
    pub source_checkpoint: &'layer ValidatedSafetensorsCheckpoint,
}

impl CudaLayerQuantization<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationError`] of an input or projection that cannot be quantized, or of keys or values whose calibration maximum is not positive and finite.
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
        gptq_solver: &mut CudaGptqSolver,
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
        .try_for_each(|input| {
            self.quantize_projections_reading_one_input(input, gptq_solver, writer)
        })
        .and_then(|()| match kv_cache_scales {
            KvCacheScales::Absent => Ok(()),
            KvCacheScales::Static {
                key_scale_tensor_name,
                value_scale_tensor_name,
            } => self
                .downloaded_maximum(&regions.key_absolute_maximum)
                .and_then(|maximum| {
                    Self::positive_finite(maximum).ok_or(
                        CudaShardQuantizationError::KeyActivationMaximumNotPositiveFinite {
                            maximum,
                        },
                    )
                })
                .and_then(|maximum| {
                    Self::write_kv_cache_scale(writer, key_scale_tensor_name, maximum)
                })
                .and_then(|()| self.downloaded_maximum(&regions.value_absolute_maximum))
                .and_then(|maximum| {
                    Self::positive_finite(maximum).ok_or(
                        CudaShardQuantizationError::ValueActivationMaximumNotPositiveFinite {
                            maximum,
                        },
                    )
                })
                .and_then(|maximum| {
                    Self::write_kv_cache_scale(writer, value_scale_tensor_name, maximum)
                }),
        })
    }

    fn downloaded_maximum(
        &self,
        maximum: &CudaDeviceRegion,
    ) -> Result<f32, CudaShardQuantizationError> {
        CudaCalibrationStatistics::downloaded_maximum(self.device, maximum)
    }

    fn input_global_scale(
        &self,
        CudaProjectionInputStatisticRegions {
            absolute_maximum, ..
        }: &CudaProjectionInputStatisticRegions,
    ) -> Result<f32, CudaShardQuantizationError> {
        self.downloaded_maximum(absolute_maximum)
            .and_then(|maximum| {
                Self::positive_finite(maximum).ok_or(
                    CudaShardQuantizationError::InputActivationMaximumNotPositiveFinite { maximum },
                )
            })
            .map(nvfp4_global_quantization_scale)
    }

    fn positive_finite(maximum: f32) -> Option<f32> {
        (maximum.is_finite() && maximum > 0.0).then_some(maximum)
    }

    fn projection_not_quantized(
        source_weight_tensor_name: &str,
    ) -> impl FnOnce(CudaShardQuantizationError) -> CudaShardQuantizationError + '_ {
        move |source| CudaShardQuantizationError::ProjectionNotQuantized {
            source_weight_tensor_name: source_weight_tensor_name.to_owned(),
            source: Box::new(source),
        }
    }

    fn quantize_fp8_e4m3_projection(
        &self,
        GptqProblemAndFactoredHessian {
            factored_hessian,
            problem,
        }: &GptqProblemAndFactoredHessian<'_>,
        Fp8E4m3Projection {
            source_weight_tensor_name,
            target,
        }: &Fp8E4m3Projection<'_>,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<(), CudaShardQuantizationError> {
        self.source_weights(problem, source_weight_tensor_name)
            .and_then(
                |SourceWeights {
                     row_major,
                     act_order_column_major,
                 }| {
                    let scales = Fp8E4m3ChannelScales::of_rows(&row_major);

                    factored_hessian
                        .quantized_codes(&act_order_column_major, &scales.grid())
                        .map_err(CudaShardQuantizationError::CodesNotComputed)
                        .and_then(|codes| {
                            Self::write_tensor(writer, &target.tensor_names.weight, &codes)
                        })
                        .and_then(|()| {
                            Self::write_tensor(
                                writer,
                                &target.tensor_names.weight_scale,
                                &scales.scale_bytes(),
                            )
                        })
                },
            )
            .map_err(Self::projection_not_quantized(source_weight_tensor_name))
    }

    fn quantize_nvfp4_projection(
        &self,
        GptqProblemAndFactoredHessian {
            factored_hessian,
            problem,
        }: &GptqProblemAndFactoredHessian<'_>,
        Nvfp4Projection {
            source_weight_tensor_name,
            target,
        }: &Nvfp4Projection<'_>,
        input_global_scale: f32,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<(), CudaShardQuantizationError> {
        self.source_weights(problem, source_weight_tensor_name)
            .and_then(
                |SourceWeights {
                     row_major,
                     act_order_column_major,
                 }| {
                    Nvfp4BlockWeightScales::of_rows(&row_major, target.weight_global_scale_form)
                        .map_err(CudaShardQuantizationError::Nvfp4WeightScalesNotComputed)
                        .and_then(|scales| {
                            factored_hessian
                                .quantized_codes(&act_order_column_major, &scales.grid())
                                .map_err(CudaShardQuantizationError::CodesNotComputed)
                                .and_then(|codes| {
                                    Self::write_tensor(
                                        writer,
                                        &target.tensor_names.packed,
                                        &packed_e2m1_codes(&codes),
                                    )
                                })
                                .and_then(|()| {
                                    Self::write_tensor(
                                        writer,
                                        &target.tensor_names.block_scale,
                                        scales.block_scale_codes(),
                                    )
                                })
                                .and_then(|()| {
                                    Self::write_tensor(
                                        writer,
                                        &target.tensor_names.weight_global_scale,
                                        &scales.global_scale_bytes(),
                                    )
                                })
                                .and_then(|()| {
                                    writer
                                        .write_values_from_f32(
                                            &target.tensor_names.input_global_scale,
                                            &[input_global_scale],
                                        )
                                        .map_err(CudaShardQuantizationError::TensorNotWritten)
                                })
                        })
                },
            )
            .map_err(Self::projection_not_quantized(source_weight_tensor_name))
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
        gptq_solver: &mut CudaGptqSolver,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<(), CudaShardQuantizationError> {
        if projections.is_empty() {
            return Ok(());
        }

        let fp8_e4m3_projections: Vec<Fp8E4m3Projection<'_>> = projections
            .iter()
            .filter_map(
                |QuantizedProjection {
                     source_weight_tensor_name,
                     target,
                     ..
                 }| match target {
                    QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(target) => {
                        Some(Fp8E4m3Projection {
                            source_weight_tensor_name,
                            target,
                        })
                    }
                    QuantizedProjectionTarget::Nvfp4(_) => None,
                },
            )
            .collect();
        let nvfp4_projections: Vec<Nvfp4Projection<'_>> = projections
            .iter()
            .filter_map(
                |QuantizedProjection {
                     source_weight_tensor_name,
                     target,
                     ..
                 }| match target {
                    QuantizedProjectionTarget::Nvfp4(target) => Some(Nvfp4Projection {
                        source_weight_tensor_name,
                        target,
                    }),
                    QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(_) => None,
                },
            )
            .collect();

        NonZeroUsize::try_from(*input_width)
            .map_err(CudaShardQuantizationError::InputWidthExceedsUsize)
            .and_then(|column_count| {
                gptq_solver
                    .f32_square_hessian_holding_upper_triangle(
                        self.device,
                        &statistics.gram,
                        *input_width,
                    )
                    .map_err(CudaShardQuantizationError::HessianNotConvertedToFloats)
                    .and_then(|gram| {
                        GptqProblem::of_upper_triangle_of_square_hessian(&gram, column_count)
                            .map_err(CudaShardQuantizationError::GptqProblemNotPosed)
                    })
            })
            .and_then(|problem| {
                gptq_solver
                    .factored_hessian(self.device, &problem)
                    .map_err(CudaShardQuantizationError::HessianNotFactored)
                    .and_then(|factored| {
                        let input = GptqProblemAndFactoredHessian {
                            factored_hessian: &factored,
                            problem: &problem,
                        };

                        fp8_e4m3_projections
                            .iter()
                            .try_for_each(|projection| {
                                self.quantize_fp8_e4m3_projection(&input, projection, writer)
                            })
                            .and_then(|()| {
                                if nvfp4_projections.is_empty() {
                                    return Ok(());
                                }

                                self.input_global_scale(statistics)
                                    .and_then(|input_global_scale| {
                                        nvfp4_projections.iter().try_for_each(|projection| {
                                            self.quantize_nvfp4_projection(
                                                &input,
                                                projection,
                                                input_global_scale,
                                                writer,
                                            )
                                        })
                                    })
                            })
                    })
            })
            .map_err(
                |source| CudaShardQuantizationError::ProjectionsReadingOneInputNotQuantized {
                    source_weight_tensor_names: projections
                        .iter()
                        .map(
                            |QuantizedProjection {
                                 source_weight_tensor_name,
                                 ..
                             }| source_weight_tensor_name.clone(),
                        )
                        .collect(),
                    source: Box::new(source),
                },
            )
    }

    fn source_weights(
        &self,
        problem: &GptqProblem,
        source_weight_tensor_name: &str,
    ) -> Result<SourceWeights, CudaShardQuantizationError> {
        self.source_checkpoint
            .tensor(source_weight_tensor_name)
            .map_err(CudaShardQuantizationError::SourceTensorNotLocated)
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
            .and_then(|values| {
                let weight_count = values.len();
                let column_count = problem.column_count.get();

                WeightRows::of_whole_rows(values, problem.column_count).ok_or(
                    CudaShardQuantizationError::SourceWeightsNotWholeRows {
                        weight_count,
                        column_count,
                    },
                )
            })
            .and_then(|row_major| {
                problem
                    .act_order_column_major_weights(&row_major)
                    .map_err(CudaShardQuantizationError::WeightsNotPermuted)
                    .map(|act_order_column_major| SourceWeights {
                        row_major,
                        act_order_column_major,
                    })
            })
    }

    fn write_kv_cache_scale(
        writer: &mut SafetensorsShardWriter,
        tensor_name: &str,
        maximum: f32,
    ) -> Result<(), CudaShardQuantizationError> {
        writer
            .write_values_from_f32(
                tensor_name,
                &[Fp8E4m3ChannelScales::scale_of_absolute_maximum(maximum)],
            )
            .map_err(CudaShardQuantizationError::TensorNotWritten)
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
