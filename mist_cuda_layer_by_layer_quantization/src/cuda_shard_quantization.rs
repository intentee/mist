use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_gptq::cuda_gptq_solver::CudaGptqSolver;
use mist_cuda_gptq::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_single_layer_streaming::cuda_activation_store::CudaActivationStore;
use mist_cuda_single_layer_streaming::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use mist_cuda_single_layer_streaming::cuda_single_layer_pass::CudaSingleLayerPass;
use mist_cuda_single_layer_streaming::cuda_single_layer_requests::CudaSingleLayerRequests;
use mist_cuda_single_layer_streaming::cuda_single_layer_runner::CudaSingleLayerRunner;
use mist_model_variant::model_variant::ModelVariant;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_quantization_plan::layer_quantization_plan::LayerQuantizationPlan;
use mist_quantization_plan::projections_reading_one_input::ProjectionsReadingOneInput;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantized_projection::QuantizedProjection;
use mist_quantization_plan::quantized_projection_target::QuantizedProjectionTarget;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_shard_writer::safetensors_shard_writer::SafetensorsShardWriter;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;

use crate::calibration_statistic_widths::CalibrationStatisticWidths;
use crate::calibration_statistics_and_gptq_solver::CalibrationStatisticsAndGptqSolver;
use crate::cuda_calibration_statistics::CudaCalibrationStatistics;
use crate::cuda_evaluation_readouts::CudaEvaluationReadouts;
use crate::cuda_kernels_and_evaluation_readouts::CudaKernelsAndEvaluationReadouts;
use crate::cuda_layer_quantization::CudaLayerQuantization;
use crate::cuda_shard_quantization_error::CudaShardQuantizationError;

struct EvaluationRequests<'requests> {
    reference: CudaSingleLayerRequests<'requests>,
    quantized: CudaSingleLayerRequests<'requests>,
}

#[derive(Clone, Copy)]
struct LayerPassPurposes {
    calibration_statistics: CudaForwardPassPurpose,
    advance_through_source_layer: CudaForwardPassPurpose,
    advance_through_quantized_layer: CudaForwardPassPurpose,
}

struct RunnerPurposesAndRequests<'requests> {
    runner: CudaSingleLayerRunner<'requests>,
    purposes: LayerPassPurposes,
    calibration_requests: CudaSingleLayerRequests<'requests>,
    evaluation_requests_without_hidden_state_readouts: EvaluationRequests<'requests>,
    evaluation_requests_with_hidden_state_readouts: EvaluationRequests<'requests>,
}

struct ReadoutsOfLayerPasses {
    kernels: KernelFamilies,
    source_layer_readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
    quantized_layer_readout_vectors_of_each_request: Vec<Vec<DecisionRowReadoutVectors>>,
}

#[derive(Clone, Copy)]
pub struct CudaShardQuantization<'job> {
    pub plan: &'job QuantizationPlan,
    pub source_checkpoint: &'job ValidatedSafetensorsCheckpoint,
    pub target_variant: &'job dyn ModelVariant,
    pub store: &'job CudaActivationStore,
    pub calibration_requests: &'job [DecisionRowsRequest],
    pub reference_evaluation_requests: &'job [DecisionRowsRequest],
    pub quantized_evaluation_requests: &'job [DecisionRowsRequest],
    pub source_whole_model_bytes_per_kv_page: NonZeroU64,
    pub target_whole_model_bytes_per_kv_page: NonZeroU64,
    pub step_capacity: CudaBackendStepCapacity,
    pub output_shard_path: &'job Path,
    pub memory_budget_bytes: u64,
    pub interrupted: &'job AtomicBool,
}

impl CudaShardQuantization<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationError`] of calibration that does not fit the device, of a layer that cannot be calibrated, quantized or advanced, or of a shard that cannot be written.
    pub fn quantize_and_read_out_evaluation_requests(
        &self,
        kernels: KernelFamilies,
    ) -> Result<CudaKernelsAndEvaluationReadouts, CudaShardQuantizationError> {
        self.output_shard_with_copied_tensors()
            .and_then(|mut writer| {
                ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                    &self.plan.target_schemas,
                    &[PathBuf::from(self.output_shard_path)],
                )
                .map_err(CudaShardQuantizationError::OutputCheckpointNotValidated)
                .and_then(|output_checkpoint| {
                    self.reserved_calibration_statistics_and_gptq_solver(&kernels)
                        .and_then(|mut statistics_and_gptq_solver| {
                            self.quantize_layer_by_layer(
                                kernels,
                                &output_checkpoint,
                                &mut statistics_and_gptq_solver,
                                &mut writer,
                            )
                            .and_then(|readouts| {
                                writer
                                    .finish()
                                    .map_err(CudaShardQuantizationError::OutputShardNotFinished)
                                    .and_then(|()| {
                                        statistics_and_gptq_solver
                                            .released(readouts.kernels.device())
                                    })
                                    .map(|()| readouts)
                            })
                        })
                        .map(
                            |ReadoutsOfLayerPasses {
                                 kernels,
                                 source_layer_readout_vectors_of_each_request,
                                 quantized_layer_readout_vectors_of_each_request,
                             }| {
                                let calibration_request_count = self.calibration_requests.len();

                                CudaKernelsAndEvaluationReadouts {
                                    kernels,
                                    evaluation_readouts: CudaEvaluationReadouts {
                                        reference_readout_vectors_of_each_request:
                                            source_layer_readout_vectors_of_each_request
                                                .into_iter()
                                                .skip(calibration_request_count)
                                                .collect(),
                                        quantized_readout_vectors_of_each_request:
                                            quantized_layer_readout_vectors_of_each_request,
                                    },
                                }
                            },
                        )
                })
            })
    }

    fn advance_passes_through_quantized_layer<'pass, 'requests>(
        runner: &mut CudaSingleLayerRunner<'_>,
        kernels: KernelFamilies,
        quantized_single_layer_layout: &DecoderLayout,
        output_checkpoint: &ValidatedSafetensorsCheckpoint,
        mut quantized_evaluation_pass: CudaSingleLayerPass<'pass, 'requests>,
        calibration_pass_unless_last_layer: Option<CudaSingleLayerPass<'pass, 'requests>>,
    ) -> Result<CudaDecisionRowReadouts, CudaShardQuantizationError> {
        match calibration_pass_unless_last_layer {
            Some(mut calibration_pass) => runner.run(
                kernels,
                quantized_single_layer_layout,
                output_checkpoint,
                &mut calibration_pass,
                slice::from_mut(&mut quantized_evaluation_pass),
            ),
            None => runner.run(
                kernels,
                quantized_single_layer_layout,
                output_checkpoint,
                &mut quantized_evaluation_pass,
                &mut [],
            ),
        }
        .map_err(CudaShardQuantizationError::ActivationStoreNotAdvanced)
    }

    fn every_layer_quantized(
        &self,
        mut runner_purposes_and_requests: RunnerPurposesAndRequests<'_>,
        kernels: KernelFamilies,
        statistics_and_gptq_solver: &mut CalibrationStatisticsAndGptqSolver,
        writer: &mut SafetensorsShardWriter,
        output_checkpoint: &ValidatedSafetensorsCheckpoint,
    ) -> Result<ReadoutsOfLayerPasses, CudaShardQuantizationError> {
        self.plan
            .layers
            .iter()
            .try_fold(
                ReadoutsOfLayerPasses {
                    kernels,
                    source_layer_readout_vectors_of_each_request: Vec::new(),
                    quantized_layer_readout_vectors_of_each_request: Vec::new(),
                },
                |ReadoutsOfLayerPasses { kernels, .. }, layer| {
                    self.quantize_layer(
                        &mut runner_purposes_and_requests,
                        kernels,
                        layer,
                        statistics_and_gptq_solver,
                        writer,
                        output_checkpoint,
                    )
                },
            )
            .and_then(|readouts| {
                runner_purposes_and_requests
                    .runner
                    .released(readouts.kernels.device())
                    .map_err(CudaShardQuantizationError::SingleLayerArenaNotReleased)
                    .map(|()| readouts)
            })
    }

    fn gptq_solver_capacity(&self) -> Result<CudaGptqSolverCapacity, CudaShardQuantizationError> {
        self.plan
            .layers
            .iter()
            .flat_map(LayerQuantizationPlan::quantized_projections)
            .map(Self::projection_gptq_solver_capacity)
            .collect::<Result<Vec<CudaGptqSolverCapacity>, CudaShardQuantizationError>>()
            .and_then(|capacities| {
                capacities
                    .iter()
                    .map(
                        |&CudaGptqSolverCapacity {
                             hessian_columns, ..
                         }| hessian_columns,
                    )
                    .max()
                    .zip(
                        capacities
                            .iter()
                            .map(
                                |&CudaGptqSolverCapacity {
                                     tensor_weight_count,
                                     ..
                                 }| tensor_weight_count,
                            )
                            .max(),
                    )
                    .zip(
                        capacities
                            .iter()
                            .map(
                                |&CudaGptqSolverCapacity {
                                     tensor_group_scale_count,
                                     ..
                                 }| tensor_group_scale_count,
                            )
                            .max(),
                    )
                    .map(
                        |((hessian_columns, tensor_weight_count), tensor_group_scale_count)| {
                            CudaGptqSolverCapacity {
                                hessian_columns,
                                tensor_weight_count,
                                tensor_group_scale_count,
                            }
                        },
                    )
                    .ok_or(CudaShardQuantizationError::NoProjectionToQuantize)
            })
    }

    fn output_shard_with_copied_tensors(
        &self,
    ) -> Result<SafetensorsShardWriter, CudaShardQuantizationError> {
        SafetensorsShardWriter::create(
            self.output_shard_path,
            &self.plan.target_schemas.consumed.entries,
        )
        .map_err(CudaShardQuantizationError::OutputShardNotCreated)
        .and_then(|mut writer| {
            self.plan
                .copied_tensors
                .iter()
                .try_for_each(|TensorSchemaEntry { name, .. }| {
                    self.source_checkpoint
                        .tensor(name)
                        .map_err(CudaShardQuantizationError::SourceTensorNotLocated)
                        .and_then(|tensor| {
                            tensor
                                .read_bytes()
                                .map_err(CudaShardQuantizationError::SourceTensorNotRead)
                        })
                        .and_then(|bytes| {
                            writer
                                .write_tensor(name, &bytes)
                                .map_err(CudaShardQuantizationError::TensorNotWritten)
                        })
                })
                .map(|()| writer)
        })
    }

    fn projection_gptq_solver_capacity(
        QuantizedProjection {
            shape:
                ProjectionShape {
                    input_width: projection_input_width,
                    output_width,
                },
            target,
            ..
        }: &QuantizedProjection,
    ) -> Result<CudaGptqSolverCapacity, CudaShardQuantizationError> {
        let input_width = projection_input_width.columns();

        match target {
            QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(_) => Ok(NonZeroU32::MIN),
            QuantizedProjectionTarget::Nvfp4(_) => projection_input_width
                .nvfp4_row_bytes()
                .map(Nvfp4RowBytes::block_scale_byte_count)
                .ok_or(CudaShardQuantizationError::Nvfp4ColumnsNotWholeBlocks { input_width }),
        }
        .and_then(|group_scales_per_row| {
            NonZeroUsize::try_from(*output_width)
                .ok()
                .and_then(|rows| {
                    NonZeroUsize::try_from(input_width)
                        .ok()
                        .and_then(|columns| rows.checked_mul(columns))
                        .zip(
                            NonZeroUsize::try_from(group_scales_per_row)
                                .ok()
                                .and_then(|scales_per_row| scales_per_row.checked_mul(rows)),
                        )
                })
                .map(
                    |(tensor_weight_count, tensor_group_scale_count)| CudaGptqSolverCapacity {
                        hessian_columns: input_width,
                        tensor_weight_count,
                        tensor_group_scale_count,
                    },
                )
                .ok_or(
                    CudaShardQuantizationError::ProjectionGptqSolverCapacityExceedsUsize {
                        output_width: *output_width,
                        input_width,
                    },
                )
        })
    }

    fn quantize_layer(
        &self,
        RunnerPurposesAndRequests {
            runner,
            purposes:
                LayerPassPurposes {
                    calibration_statistics,
                    advance_through_source_layer,
                    advance_through_quantized_layer,
                },
            calibration_requests,
            evaluation_requests_without_hidden_state_readouts,
            evaluation_requests_with_hidden_state_readouts,
        }: &mut RunnerPurposesAndRequests<'_>,
        kernels: KernelFamilies,
        layer: &LayerQuantizationPlan,
        CalibrationStatisticsAndGptqSolver {
            statistics,
            gptq_solver,
        }: &mut CalibrationStatisticsAndGptqSolver,
        writer: &mut SafetensorsShardWriter,
        output_checkpoint: &ValidatedSafetensorsCheckpoint,
    ) -> Result<ReadoutsOfLayerPasses, CudaShardQuantizationError> {
        let layer_index = layer.layer_index;
        let is_last_layer = self
            .plan
            .layers
            .last()
            .is_some_and(|last_layer| ptr::eq(layer, last_layer));
        let EvaluationRequests {
            reference: reference_evaluation_requests,
            quantized: quantized_evaluation_requests,
        } = if is_last_layer {
            evaluation_requests_with_hidden_state_readouts
        } else {
            evaluation_requests_without_hidden_state_readouts
        };

        (!self.interrupted.load(Ordering::Relaxed))
            .then_some(())
            .ok_or(CudaShardQuantizationError::Interrupted { layer_index })
            .and_then(|()| {
                statistics
                    .zero(kernels.device())
                    .and_then(|()| {
                        runner
                            .single_layer_layout(&self.plan.source_layout, layer_index)
                            .and_then(|source_single_layer_layout| {
                                runner.run(
                                    kernels,
                                    &source_single_layer_layout,
                                    self.source_checkpoint,
                                    &mut CudaSingleLayerPass::new(
                                        *calibration_statistics,
                                        calibration_requests,
                                    ),
                                    slice::from_mut(&mut CudaSingleLayerPass::new(
                                        *advance_through_source_layer,
                                        reference_evaluation_requests,
                                    )),
                                )
                            })
                            .map_err(CudaShardQuantizationError::SourceLayerPassesNotRun)
                    })
                    .and_then(
                        |CudaDecisionRowReadouts {
                             kernels,
                             readout_vectors_of_each_request:
                                 source_layer_readout_vectors_of_each_request,
                         }| {
                            CudaLayerQuantization {
                                device: kernels.device(),
                                statistics,
                                source_checkpoint: self.source_checkpoint,
                            }
                            .quantize(layer, gptq_solver, writer)
                            .and_then(|()| {
                                runner
                                    .single_layer_layout(&self.plan.target_layout, layer_index)
                                    .map_err(CudaShardQuantizationError::ActivationStoreNotAdvanced)
                                    .and_then(|quantized_single_layer_layout| {
                                        Self::advance_passes_through_quantized_layer(
                                            runner,
                                            kernels,
                                            &quantized_single_layer_layout,
                                            output_checkpoint,
                                            CudaSingleLayerPass::new(
                                                *advance_through_quantized_layer,
                                                quantized_evaluation_requests,
                                            ),
                                            (!is_last_layer).then(|| {
                                                CudaSingleLayerPass::new(
                                                    *advance_through_quantized_layer,
                                                    calibration_requests,
                                                )
                                            }),
                                        )
                                    })
                            })
                            .map(
                                |CudaDecisionRowReadouts {
                                     kernels,
                                     readout_vectors_of_each_request:
                                         quantized_layer_readout_vectors_of_each_request,
                                 }| ReadoutsOfLayerPasses {
                                    kernels,
                                    source_layer_readout_vectors_of_each_request,
                                    quantized_layer_readout_vectors_of_each_request,
                                },
                            )
                        },
                    )
                    .map_err(|source| CudaShardQuantizationError::LayerNotQuantized {
                        layer_index,
                        source: Box::new(source),
                    })
            })
    }

    fn quantize_layer_by_layer(
        &self,
        kernels: KernelFamilies,
        output_checkpoint: &ValidatedSafetensorsCheckpoint,
        statistics_and_gptq_solver: &mut CalibrationStatisticsAndGptqSolver,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<ReadoutsOfLayerPasses, CudaShardQuantizationError> {
        statistics_and_gptq_solver
            .single_layer_memory_budget_bytes(self.store, self.memory_budget_bytes)
            .and_then(|single_layer_memory_budget_bytes| {
                let store = self.store;
                let without_hidden_state_readouts =
                    |requests: &[DecisionRowsRequest]| -> Vec<DecisionRowsRequest> {
                        requests
                            .iter()
                            .map(DecisionRowsRequest::without_final_hidden_state_readouts)
                            .collect()
                    };
                let calibration_requests_without_hidden_state_readouts =
                    without_hidden_state_readouts(self.calibration_requests);
                let reference_evaluation_requests_without_hidden_state_readouts =
                    without_hidden_state_readouts(self.reference_evaluation_requests);
                let quantized_evaluation_requests_without_hidden_state_readouts =
                    without_hidden_state_readouts(self.quantized_evaluation_requests);
                let source_placement =
                    store.with_whole_model_kv_page_size(self.source_whole_model_bytes_per_kv_page);
                let runner_purposes_and_requests = RunnerPurposesAndRequests {
                    runner: CudaSingleLayerRunner::new(
                        self.target_variant,
                        single_layer_memory_budget_bytes,
                        store.row_count,
                        self.step_capacity,
                        self.plan
                            .copied_tensors
                            .iter()
                            .map(|TensorSchemaEntry { name, .. }| name.clone())
                            .collect(),
                    ),
                    purposes: LayerPassPurposes {
                        calibration_statistics: CudaForwardPassPurpose::CalibrationStatistics {
                            activation_store_and_kv_page_size: source_placement,
                            statistics: statistics_and_gptq_solver.statistics.regions,
                        },
                        advance_through_source_layer:
                            CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
                                activation_store_and_kv_page_size: source_placement,
                            },
                        advance_through_quantized_layer:
                            CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
                                activation_store_and_kv_page_size: store
                                    .with_whole_model_kv_page_size(
                                        self.target_whole_model_bytes_per_kv_page,
                                    ),
                            },
                    },
                    calibration_requests: CudaSingleLayerRequests::new(
                        &calibration_requests_without_hidden_state_readouts,
                    ),
                    evaluation_requests_without_hidden_state_readouts: EvaluationRequests {
                        reference: CudaSingleLayerRequests::new(
                            &reference_evaluation_requests_without_hidden_state_readouts,
                        ),
                        quantized: CudaSingleLayerRequests::new(
                            &quantized_evaluation_requests_without_hidden_state_readouts,
                        ),
                    },
                    evaluation_requests_with_hidden_state_readouts: EvaluationRequests {
                        reference: CudaSingleLayerRequests::new(self.reference_evaluation_requests),
                        quantized: CudaSingleLayerRequests::new(self.quantized_evaluation_requests),
                    },
                };
                self.every_layer_quantized(
                    runner_purposes_and_requests,
                    kernels,
                    statistics_and_gptq_solver,
                    writer,
                    output_checkpoint,
                )
            })
    }

    fn reserved_calibration_statistics_and_gptq_solver(
        &self,
        kernels: &KernelFamilies,
    ) -> Result<CalibrationStatisticsAndGptqSolver, CudaShardQuantizationError> {
        self.statistic_widths()
            .and_then(|widths| CudaCalibrationStatistics::reserved(kernels.device(), widths))
            .and_then(|statistics| {
                self.gptq_solver_capacity()
                    .and_then(|capacity| {
                        CudaGptqSolver::reserve(kernels.device(), capacity)
                            .map_err(CudaShardQuantizationError::GptqSolverNotReserved)
                    })
                    .map(|gptq_solver| CalibrationStatisticsAndGptqSolver {
                        statistics,
                        gptq_solver,
                    })
            })
    }

    fn statistic_widths(&self) -> Result<CalibrationStatisticWidths, CudaShardQuantizationError> {
        let widest = |input_of: fn(&LayerQuantizationPlan) -> &ProjectionsReadingOneInput| {
            self.plan
                .layers
                .iter()
                .map(|layer| input_of(layer).input_width)
                .max()
        };

        widest(
            |LayerQuantizationPlan {
                 token_mixer_output_projection_input,
                 ..
             }| token_mixer_output_projection_input,
        )
        .zip(widest(
            |LayerQuantizationPlan {
                 down_projection_input,
                 ..
             }| down_projection_input,
        ))
        .map(
            |(token_mixer_output_projection_input, down_projection_input)| {
                CalibrationStatisticWidths {
                    hidden: self.plan.source_layout.embedding.width,
                    token_mixer_output_projection_input,
                    down_projection_input,
                }
            },
        )
        .ok_or(CudaShardQuantizationError::NoProjectionToQuantize)
    }
}
