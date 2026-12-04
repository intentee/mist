use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_single_layer_streaming::activation_store_requests::ActivationStoreRequests;
use mist_cuda_single_layer_streaming::cuda_activation_store::CudaActivationStore;
use mist_cuda_single_layer_streaming::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use mist_cuda_single_layer_streaming::cuda_single_layer_runner::CudaSingleLayerRunner;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_model_variant::model_variant::ModelVariant;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_quantization_plan::layer_quantization_plan::LayerQuantizationPlan;
use mist_quantization_plan::projections_reading_one_input::ProjectionsReadingOneInput;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantized_projection::QuantizedProjection;
use mist_quantization_plan::quantized_projection_target::QuantizedProjectionTarget;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_shard_writer::safetensors_shard_writer::SafetensorsShardWriter;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::calibration_resources::CalibrationResources;
use crate::calibration_statistic_widths::CalibrationStatisticWidths;
use crate::cuda_calibration_statistics::CudaCalibrationStatistics;
use crate::cuda_layer_quantization::CudaLayerQuantization;
use crate::cuda_quantized_shard::CudaQuantizedShard;
use crate::cuda_shard_quantization_error::CudaShardQuantizationError;

#[derive(Clone, Copy)]
pub struct CudaShardQuantization<'job> {
    pub plan: &'job QuantizationPlan,
    pub source_checkpoint: &'job ValidatedSafetensorsCheckpoint,
    pub target_variant: &'job dyn ModelVariant,
    pub calibration_requests: &'job [DecisionRowsRequest],
    pub output_shard_path: &'job Path,
    pub memory_budget_bytes: u64,
    pub interrupted: &'job AtomicBool,
}

impl CudaShardQuantization<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationError`] of calibration that does not fit the device, or of a single-layer backend, Hessian or tensor that cannot be computed or written.
    pub fn run(
        &self,
        kernels: CudaKernels,
    ) -> Result<CudaQuantizedShard, CudaShardQuantizationError> {
        let source_tensors: BTreeMap<String, LocatedTensor> = self
            .source_checkpoint
            .tensors
            .iter()
            .map(|tensor| (tensor.schema_entry.name.clone(), tensor.clone()))
            .collect();

        self.output_shard_with_copied_tensors(self.plan, &source_tensors)
            .and_then(|mut writer| {
                ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                    self.target_variant.architecture(),
                    &[PathBuf::from(self.output_shard_path)],
                )
                .map_err(CudaShardQuantizationError::OutputCheckpointNotValidated)
                .and_then(|output_checkpoint| {
                    self.calibration_resources(&kernels, self.plan, &source_tensors)
                        .and_then(|mut resources| {
                            self.quantize_layer_by_layer(
                                kernels,
                                self.plan,
                                &source_tensors,
                                &output_checkpoint,
                                &mut resources,
                                &mut writer,
                            )
                            .and_then(|kernels| {
                                writer
                                    .finish()
                                    .map_err(CudaShardQuantizationError::OutputShardNotFinished)
                                    .and_then(|()| resources.released(kernels.device()))
                                    .map(|()| CudaQuantizedShard {
                                        kernels,
                                        checkpoint: output_checkpoint,
                                    })
                            })
                        })
                })
            })
    }

    fn calibration_resources(
        &self,
        kernels: &CudaKernels,
        plan: &QuantizationPlan,
        source_tensors: &BTreeMap<String, LocatedTensor>,
    ) -> Result<CalibrationResources, CudaShardQuantizationError> {
        let embedding = &plan.source_layout.embedding;

        ActivationStoreRequests::of_rendered_requests(self.calibration_requests)
            .map_err(CudaShardQuantizationError::CalibrationRequestsNotStored)
            .and_then(|store_requests| {
                source_tensors
                    .get(&embedding.tensor_name)
                    .ok_or(CudaShardQuantizationError::SourceTensorNotLocated)
                    .and_then(|embedding_tensor| {
                        CudaActivationStore::gathered_from_embedding(
                            kernels,
                            embedding,
                            embedding_tensor,
                            &store_requests.prompt_token_id_of_each_store_row,
                        )
                        .map_err(CudaShardQuantizationError::ActivationStoreNotGathered)
                    })
                    .and_then(|store| {
                        Self::statistic_widths(plan)
                            .and_then(|widths| {
                                CudaCalibrationStatistics::reserved(kernels.device(), widths)
                            })
                            .and_then(|statistics| {
                                Self::gptq_workspace_size(plan)
                                    .and_then(|capacity| {
                                        CudaGptqWorkspace::reserve(kernels.device(), capacity)
                                            .map_err(
                                            CudaShardQuantizationError::GptqWorkspaceNotReserved,
                                        )
                                    })
                                    .map(|gptq| CalibrationResources {
                                        store_requests,
                                        store,
                                        statistics,
                                        gptq,
                                    })
                            })
                    })
            })
    }

    fn gptq_workspace_size(
        QuantizationPlan { layers, .. }: &QuantizationPlan,
    ) -> Result<CudaGptqWorkspaceSize, CudaShardQuantizationError> {
        let projections: Vec<&QuantizedProjection> = layers
            .iter()
            .flat_map(
                |LayerQuantizationPlan {
                     token_mixer_input,
                     token_mixer_output_projection_input,
                     gate_and_up_projection_input,
                     down_projection_input,
                     ..
                 }| {
                    [
                        token_mixer_input,
                        token_mixer_output_projection_input,
                        gate_and_up_projection_input,
                        down_projection_input,
                    ]
                },
            )
            .flat_map(|ProjectionsReadingOneInput { projections, .. }| projections)
            .collect();
        let largest = |measure: &dyn Fn(&QuantizedProjection) -> Option<usize>| {
            projections
                .iter()
                .map(|projection| measure(projection))
                .try_fold(0_usize, |largest, count| {
                    count.map(|count| largest.max(count))
                })
                .and_then(NonZeroUsize::new)
        };
        let rows = |QuantizedProjection { shape, .. }: &QuantizedProjection| {
            usize::try_from(shape.output_width.get()).ok()
        };
        let columns = |QuantizedProjection { shape, .. }: &QuantizedProjection| {
            usize::try_from(shape.input_width.get()).ok()
        };

        projections
            .iter()
            .map(|QuantizedProjection { shape, .. }| shape.input_width)
            .max()
            .zip(largest(&|projection| {
                rows(projection)
                    .zip(columns(projection))
                    .and_then(|(rows, columns)| rows.checked_mul(columns))
            }))
            .zip(largest(&|projection| match &projection.target {
                QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(_) => rows(projection),
                QuantizedProjectionTarget::Nvfp4(_) => {
                    Nvfp4RowBytes::of_input_columns(projection.shape.input_width)
                        .and_then(
                            |Nvfp4RowBytes {
                                 block_scale_byte_count,
                                 ..
                             }| {
                                usize::try_from(block_scale_byte_count.get()).ok()
                            },
                        )
                        .zip(rows(projection))
                        .and_then(|(scales_per_row, rows)| scales_per_row.checked_mul(rows))
                }
            }))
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
    }

    fn output_shard_with_copied_tensors(
        &self,
        QuantizationPlan {
            copied_tensors,
            target_schema,
            ..
        }: &QuantizationPlan,
        source_tensors: &BTreeMap<String, LocatedTensor>,
    ) -> Result<SafetensorsShardWriter, CudaShardQuantizationError> {
        SafetensorsShardWriter::create(self.output_shard_path, &target_schema.entries)
            .map_err(CudaShardQuantizationError::OutputShardNotCreated)
            .and_then(|mut writer| {
                copied_tensors
                    .iter()
                    .try_for_each(|TensorSchemaEntry { name, .. }| {
                        source_tensors
                            .get(name)
                            .ok_or(CudaShardQuantizationError::SourceTensorNotLocated)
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

    fn quantize_layer_by_layer(
        &self,
        kernels: CudaKernels,
        QuantizationPlan {
            source_layout,
            target_layout,
            layers,
            target_schema,
            ..
        }: &QuantizationPlan,
        source_tensors: &BTreeMap<String, LocatedTensor>,
        output_checkpoint: &ValidatedSafetensorsCheckpoint,
        resources: &mut CalibrationResources,
        writer: &mut SafetensorsShardWriter,
    ) -> Result<CudaKernels, CudaShardQuantizationError> {
        let target_entries: BTreeMap<String, TensorSchemaEntry> = target_schema
            .entries
            .iter()
            .map(|entry| (entry.name.clone(), entry.clone()))
            .collect();
        let max_context_tokens = self.target_variant.max_context_tokens();

        resources
            .single_layer_memory_budget_bytes(self.memory_budget_bytes)
            .and_then(|single_layer_memory_budget_bytes| {
                let CalibrationResources {
                    store_requests,
                    store,
                    statistics,
                    gptq,
                } = resources;
                let placement = |layout: &DecoderLayout| {
                    store
                        .with_whole_model_kv_page_size(layout, max_context_tokens)
                        .map_err(CudaShardQuantizationError::WholeModelKvPageNotSized)
                };

        placement(source_layout).and_then(|source_placement| {
            placement(target_layout).and_then(|target_placement| {
                    let runner = CudaSingleLayerRunner {
                        variant: self.target_variant,
                        single_layer_memory_budget_bytes,
                        requests: &store_requests.requests,
                        activation_row_count: store.row_count,
                    };

                    layers.iter().try_fold(kernels, |kernels, layer| {
                        (!self.interrupted.load(Ordering::Relaxed))
                            .then_some(())
                            .ok_or(CudaShardQuantizationError::Interrupted {
                                layer_index: layer.layer_index,
                            })
                            .and_then(|()| statistics.zero(kernels.device()))
                            .and_then(|()| {
                                runner
                                    .single_layer_weights(
                                        source_layout,
                                        layer.layer_index,
                                        self.source_checkpoint,
                                    )
                                    .and_then(|single_layer_weights| {
                                        runner.run(
                                            kernels,
                                            &single_layer_weights,
                                            CudaForwardPassPurpose::CalibrationStatistics {
                                                placement: source_placement,
                                                statistics: statistics.regions,
                                            },
                                        )
                                    })
                                    .map_err(CudaShardQuantizationError::StatisticsPassNotRun)
                            })
                            .and_then(|CudaDecisionRowReadouts { kernels, .. }| {
                                CudaLayerQuantization {
                                    kernels: &kernels,
                                    statistics,
                                    source_tensors,
                                    target_entries: &target_entries,
                                }
                                .quantize(layer, gptq, writer)
                                .and_then(|()| {
                                    runner
                                        .single_layer_weights(
                                            target_layout,
                                            layer.layer_index,
                                            output_checkpoint,
                                        )
                                        .and_then(|single_layer_weights| {
                                            runner.run(
                                                kernels,
                                                &single_layer_weights,
                                                CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
                                                    placement: target_placement,
                                                },
                                            )
                                        })
                                        .map(|CudaDecisionRowReadouts { kernels, .. }| kernels)
                                        .map_err(CudaShardQuantizationError::ActivationStoreNotAdvanced)
                                })
                            })
                    })
                })
            })
        })
    }

    fn statistic_widths(
        QuantizationPlan {
            source_layout,
            layers,
            ..
        }: &QuantizationPlan,
    ) -> Result<CalibrationStatisticWidths, CudaShardQuantizationError> {
        let widest = |input_of: fn(&LayerQuantizationPlan) -> &ProjectionsReadingOneInput| {
            layers.iter().map(|layer| input_of(layer).input_width).max()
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
                    hidden: source_layout.embedding.width,
                    token_mixer_output_projection_input,
                    down_projection_input,
                }
            },
        )
        .ok_or(CudaShardQuantizationError::NoProjectionToQuantize)
    }
}
