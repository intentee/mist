use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_single_layer_streaming::cuda_activation_store::CudaActivationStore;
use mist_cuda_single_layer_streaming::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use mist_cuda_single_layer_streaming::cuda_single_layer_pass::CudaSingleLayerPass;
use mist_cuda_single_layer_streaming::cuda_single_layer_runner::CudaSingleLayerRunner;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decoder_layout::projection_shape::ProjectionShape;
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

use crate::calibration_resources::CalibrationResources;
use crate::calibration_statistic_widths::CalibrationStatisticWidths;
use crate::cuda_calibration_statistics::CudaCalibrationStatistics;
use crate::cuda_evaluation_readouts::CudaEvaluationReadouts;
use crate::cuda_kernels_and_evaluation_readouts::CudaKernelsAndEvaluationReadouts;
use crate::cuda_layer_quantization::CudaLayerQuantization;
use crate::cuda_shard_quantization_error::CudaShardQuantizationError;

struct LayerPasses<'passes> {
    calibration_statistics: CudaSingleLayerPass<'passes>,
    source_layer_advancing: CudaSingleLayerPass<'passes>,
    quantized_layer_advancing: CudaSingleLayerPass<'passes>,
}

struct SingleLayerPasses<'passes> {
    runner: CudaSingleLayerRunner<'passes>,
    passes_before_the_last_layer: LayerPasses<'passes>,
    passes_of_the_last_layer: LayerPasses<'passes>,
    output_checkpoint: &'passes ValidatedSafetensorsCheckpoint,
}

struct ReadoutsOfLayerPasses {
    kernels: CudaKernels,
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
        kernels: CudaKernels,
    ) -> Result<CudaKernelsAndEvaluationReadouts, CudaShardQuantizationError> {
        self.output_shard_with_copied_tensors()
            .and_then(|mut writer| {
                ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                    &self.plan.target_schemas,
                    &[PathBuf::from(self.output_shard_path)],
                )
                .map_err(CudaShardQuantizationError::OutputCheckpointNotValidated)
                .and_then(|output_checkpoint| {
                    self.calibration_resources(&kernels)
                        .and_then(|mut resources| {
                            self.quantize_layer_by_layer(
                                kernels,
                                &output_checkpoint,
                                &mut resources,
                                &mut writer,
                            )
                            .and_then(|readouts| {
                                writer
                                    .finish()
                                    .map_err(CudaShardQuantizationError::OutputShardNotFinished)
                                    .and_then(|()| resources.released(readouts.kernels.device()))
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
                                            quantized_layer_readout_vectors_of_each_request
                                                .into_iter()
                                                .skip(calibration_request_count)
                                                .collect(),
                                    },
                                }
                            },
                        )
                })
            })
    }

    fn calibration_resources(
        &self,
        kernels: &CudaKernels,
    ) -> Result<CalibrationResources, CudaShardQuantizationError> {
        self.statistic_widths()
            .and_then(|widths| CudaCalibrationStatistics::reserved(kernels.device(), widths))
            .and_then(|statistics| {
                self.gptq_workspace_size()
                    .and_then(|size| {
                        CudaGptqWorkspace::reserve(kernels.device(), size)
                            .map_err(CudaShardQuantizationError::GptqWorkspaceNotReserved)
                    })
                    .map(|gptq| CalibrationResources { statistics, gptq })
            })
    }

    fn gptq_workspace_size(&self) -> Result<CudaGptqWorkspaceSize, CudaShardQuantizationError> {
        self.plan
            .layers
            .iter()
            .flat_map(LayerQuantizationPlan::quantized_projections)
            .map(Self::projection_workspace_size)
            .collect::<Result<Vec<CudaGptqWorkspaceSize>, CudaShardQuantizationError>>()
            .and_then(|sizes| {
                sizes
                    .iter()
                    .map(
                        |&CudaGptqWorkspaceSize {
                             hessian_columns, ..
                         }| hessian_columns,
                    )
                    .max()
                    .zip(
                        sizes
                            .iter()
                            .map(
                                |&CudaGptqWorkspaceSize {
                                     tensor_weight_count,
                                     ..
                                 }| tensor_weight_count,
                            )
                            .max(),
                    )
                    .zip(
                        sizes
                            .iter()
                            .map(
                                |&CudaGptqWorkspaceSize {
                                     tensor_group_scale_count,
                                     ..
                                 }| tensor_group_scale_count,
                            )
                            .max(),
                    )
                    .map(
                        |((hessian_columns, tensor_weight_count), tensor_group_scale_count)| {
                            CudaGptqWorkspaceSize {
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

    fn projection_workspace_size(
        QuantizedProjection {
            shape:
                ProjectionShape {
                    input_width,
                    output_width,
                },
            target,
            ..
        }: &QuantizedProjection,
    ) -> Result<CudaGptqWorkspaceSize, CudaShardQuantizationError> {
        match target {
            QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(_) => Ok(NonZeroU32::MIN),
            QuantizedProjectionTarget::Nvfp4(_) => Nvfp4RowBytes::of_input_columns(*input_width)
                .map(
                    |Nvfp4RowBytes {
                         block_scale_byte_count,
                         ..
                     }| block_scale_byte_count,
                )
                .ok_or(CudaShardQuantizationError::Nvfp4ColumnsNotWholeBlocks {
                    input_width: *input_width,
                }),
        }
        .and_then(|group_scales_per_row| {
            NonZeroUsize::try_from(*output_width)
                .ok()
                .and_then(|rows| {
                    NonZeroUsize::try_from(*input_width)
                        .ok()
                        .and_then(|columns| rows.checked_mul(columns))
                        .zip(
                            NonZeroUsize::try_from(group_scales_per_row)
                                .ok()
                                .and_then(|scales_per_row| scales_per_row.checked_mul(rows)),
                        )
                })
                .map(
                    |(tensor_weight_count, tensor_group_scale_count)| CudaGptqWorkspaceSize {
                        hessian_columns: *input_width,
                        tensor_weight_count,
                        tensor_group_scale_count,
                    },
                )
                .ok_or(
                    CudaShardQuantizationError::ProjectionWorkspaceExceedsUsize {
                        output_width: *output_width,
                        input_width: *input_width,
                    },
                )
        })
    }

    fn quantize_layer(
        &self,
        SingleLayerPasses {
            runner,
            output_checkpoint,
            ..
        }: &SingleLayerPasses<'_>,
        LayerPasses {
            calibration_statistics: calibration_statistics_pass,
            source_layer_advancing: source_layer_advancing_pass,
            quantized_layer_advancing: quantized_layer_advancing_pass,
        }: &LayerPasses<'_>,
        kernels: CudaKernels,
        layer: &LayerQuantizationPlan,
        CalibrationResources { statistics, gptq }: &mut CalibrationResources,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<ReadoutsOfLayerPasses, CudaShardQuantizationError> {
        let layer_index = layer.layer_index;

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
                                    calibration_statistics_pass,
                                    slice::from_ref(source_layer_advancing_pass),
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
                                kernels: &kernels,
                                statistics,
                                source_checkpoint: self.source_checkpoint,
                            }
                            .quantize(layer, gptq, writer)
                            .and_then(|()| {
                                runner
                                    .single_layer_layout(&self.plan.target_layout, layer_index)
                                    .and_then(|quantized_single_layer_layout| {
                                        runner.run(
                                            kernels,
                                            &quantized_single_layer_layout,
                                            output_checkpoint,
                                            quantized_layer_advancing_pass,
                                            &[],
                                        )
                                    })
                                    .map_err(CudaShardQuantizationError::ActivationStoreNotAdvanced)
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
        kernels: CudaKernels,
        output_checkpoint: &ValidatedSafetensorsCheckpoint,
        resources: &mut CalibrationResources,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<ReadoutsOfLayerPasses, CudaShardQuantizationError> {
        resources
            .single_layer_memory_budget_bytes(self.store, self.memory_budget_bytes)
            .and_then(|single_layer_memory_budget_bytes| {
                let store = self.store;
                let without_hidden_state_readouts = |requests: &[DecisionRowsRequest]| -> Vec<DecisionRowsRequest> {
                    requests
                        .iter()
                        .map(DecisionRowsRequest::without_final_hidden_state_readouts)
                        .collect()
                };
                let calibration_requests_without_hidden_state_readouts = without_hidden_state_readouts(self.calibration_requests);
                let reference_evaluation_requests_without_hidden_state_readouts =
                    without_hidden_state_readouts(self.reference_evaluation_requests);
                let quantized_evaluation_requests_without_hidden_state_readouts =
                    without_hidden_state_readouts(self.quantized_evaluation_requests);
                let calibration_and_quantized_evaluation_requests_without_hidden_state_readouts = [
                    calibration_requests_without_hidden_state_readouts.as_slice(),
                    &quantized_evaluation_requests_without_hidden_state_readouts,
                ]
                .concat();
                let calibration_requests_without_hidden_state_readouts_and_quantized_evaluation_requests = [
                    calibration_requests_without_hidden_state_readouts.as_slice(),
                    self.quantized_evaluation_requests,
                ]
                .concat();
                let source_placement =
                    store.with_whole_model_kv_page_size(self.source_whole_model_bytes_per_kv_page);
                let calibration_statistics_pass = CudaSingleLayerPass {
                    forward_pass_purpose: CudaForwardPassPurpose::CalibrationStatistics {
                        placement: source_placement,
                        statistics: resources.statistics.regions,
                    },
                    requests: &calibration_requests_without_hidden_state_readouts,
                };
                let source_layer_advancing_pass = |requests| CudaSingleLayerPass {
                    forward_pass_purpose: CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
                        placement: source_placement,
                    },
                    requests,
                };
                let quantized_layer_advancing_pass = |requests| CudaSingleLayerPass {
                    forward_pass_purpose: CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
                        placement: store
                            .with_whole_model_kv_page_size(self.target_whole_model_bytes_per_kv_page),
                    },
                    requests,
                };
                let passes = SingleLayerPasses {
                    runner: CudaSingleLayerRunner::new(
                        self.target_variant,
                        single_layer_memory_budget_bytes,
                        store.row_count,
                    ),
                    passes_before_the_last_layer: LayerPasses {
                        calibration_statistics: calibration_statistics_pass,
                        source_layer_advancing: source_layer_advancing_pass(
                            &reference_evaluation_requests_without_hidden_state_readouts,
                        ),
                        quantized_layer_advancing: quantized_layer_advancing_pass(
                            &calibration_and_quantized_evaluation_requests_without_hidden_state_readouts,
                        ),
                    },
                    passes_of_the_last_layer: LayerPasses {
                        calibration_statistics: calibration_statistics_pass,
                        source_layer_advancing: source_layer_advancing_pass(
                            self.reference_evaluation_requests,
                        ),
                        quantized_layer_advancing: quantized_layer_advancing_pass(
                            &calibration_requests_without_hidden_state_readouts_and_quantized_evaluation_requests,
                        ),
                    },
                    output_checkpoint,
                };
                let last_layer = self.plan.layers.last();

                self.plan.layers.iter().try_fold(
                    ReadoutsOfLayerPasses {
                        kernels,
                        source_layer_readout_vectors_of_each_request: Vec::new(),
                        quantized_layer_readout_vectors_of_each_request: Vec::new(),
                    },
                    |ReadoutsOfLayerPasses { kernels, .. }, layer| {
                        let layer_passes = if last_layer.is_some_and(|last_layer| ptr::eq(layer, last_layer)) {
                            &passes.passes_of_the_last_layer
                        } else {
                            &passes.passes_before_the_last_layer
                        };

                        self.quantize_layer(&passes, layer_passes, kernels, layer, resources, writer)
                    },
                )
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
