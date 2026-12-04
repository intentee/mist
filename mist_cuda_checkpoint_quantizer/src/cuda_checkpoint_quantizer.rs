use std::fs;
use std::io;
use std::io::Write;
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use tempfile::Builder;
use tempfile::TempDir;

use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_checkpoint_file_paths::checkpoint_location::CheckpointLocation;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_serving_device::cuda_serving_device::CudaServingDevice;
use mist_cuda_shard_quantization::cuda_quantized_shard::CudaQuantizedShard;
use mist_cuda_shard_quantization::cuda_shard_quantization::CudaShardQuantization;
use mist_cuda_single_layer_streaming::cuda_activation_store::CudaActivationStore;
use mist_cuda_single_layer_streaming::cuda_activation_store_of_requests::CudaActivationStoreOfRequests;
use mist_cuda_single_layer_streaming::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use mist_cuda_single_layer_streaming::cuda_streamed_decision_rows::CudaStreamedDecisionRows;
use mist_decision::decision_codec::DecisionCodec;
use mist_decision::rendered_round::RenderedRound;
use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_huggingface_checkpoint_pin::checkpoint_file::CheckpointFile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_kev_suite_records::expressible_records_in_file::expressible_records_in_file;
use mist_kev_suite_records::labelled_decision_request::LabelledDecisionRequest;
use mist_model_checkpoint::model_checkpoint::ModelCheckpoint;
use mist_model_checkpoint::quantized_model_checkpoint::QuantizedModelCheckpoint;
use mist_model_variant::model_variant::ModelVariant;
use mist_quantization_fidelity::accuracy_difference_interval::AccuracyDifferenceInterval;
use mist_quantization_fidelity::compared_record::ComparedRecord;
use mist_quantization_fidelity::quantization_fidelity::QuantizationFidelity;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::constants::TEMPORARY_CHECKPOINT_DIRECTORY_PREFIX;
use crate::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;
use crate::measured_quantized_checkpoint::MeasuredQuantizedCheckpoint;
use crate::quantizable_model::QuantizableModel;

struct SourceCodec<TDecisionCodec: DecisionCodec> {
    codec: TDecisionCodec,
    record_not_rendered: fn(TDecisionCodec::Error) -> CudaCheckpointQuantizerError,
    readouts_not_advanced: fn(TDecisionCodec::Error) -> CudaCheckpointQuantizerError,
}

struct QuantizationRecords {
    calibration: Vec<LabelledDecisionRequest>,
    evaluation: Vec<LabelledDecisionRequest>,
}

struct QuantizationSources<'variant, TDecisionCodec: DecisionCodec> {
    variant: &'variant dyn ModelVariant,
    checkpoint: &'variant QuantizedModelCheckpoint<'variant>,
    source_checkpoint: ValidatedSafetensorsCheckpoint,
    plan: QuantizationPlan,
    source_codec: SourceCodec<TDecisionCodec>,
    records: QuantizationRecords,
}

struct RenderedEvaluation<TPendingRound> {
    rows_requests: Vec<DecisionRowsRequest>,
    pending_rounds: Vec<TPendingRound>,
}

#[derive(Clone, Copy)]
struct QuantizationRequests<'requests> {
    store: &'requests CudaActivationStore,
    calibration: &'requests [DecisionRowsRequest],
    evaluation: &'requests [DecisionRowsRequest],
}

#[derive(Clone, Copy)]
struct WholeModelKvPageSizes {
    source: NonZeroU64,
    target: NonZeroU64,
}

struct DeviceRun<TOutput> {
    kernels: CudaKernels,
    output: TOutput,
}

struct StreamedReadouts {
    reference: Vec<Vec<DecisionRowReadoutVectors>>,
    candidate: Vec<Vec<DecisionRowReadoutVectors>>,
}

#[derive(Clone, Copy)]
struct StreamedReadoutsOfRecord<'record> {
    reference: &'record [DecisionRowReadoutVectors],
    candidate: &'record [DecisionRowReadoutVectors],
}

pub struct CudaCheckpointQuantizer<'quantizer> {
    pub model: &'quantizer QuantizableModel<'quantizer>,
    pub source_files: &'quantizer CheckpointFilePaths,
    pub tokenizer: &'quantizer ModelTokenizer,
    pub interrupted: &'quantizer AtomicBool,
}

impl CudaCheckpointQuantizer<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaCheckpointQuantizerError`] of a checkpoint directory that exists, of source files or decision records that are missing or not readable, of architectures that do not pair, of records the codec cannot render or decide in one round, of a device that cannot quantize or stream the published and the quantized decisions, or of a fidelity that cannot be reported; a failed run leaves no directory behind.
    pub fn quantize(
        &self,
        checkpoint_directory: &Path,
    ) -> Result<MeasuredQuantizedCheckpoint, CudaCheckpointQuantizerError> {
        match self.model {
            QuantizableModel::Decision2 {
                variant,
                checkpoint,
            } => self.quantized(
                *variant,
                checkpoint,
                checkpoint_directory,
                |source_paths, tokenizer| Self::decision2_codec(*variant, source_paths, tokenizer),
            ),
            QuantizableModel::Kev {
                variant,
                checkpoint,
            } => self.quantized(
                *variant,
                checkpoint,
                checkpoint_directory,
                |source_paths, tokenizer| Self::kev_codec(*variant, source_paths, tokenizer),
            ),
        }
    }

    fn calibration_requests<TDecisionCodec: DecisionCodec>(
        QuantizationSources {
            records: QuantizationRecords { calibration, .. },
            source_codec:
                SourceCodec {
                    codec,
                    record_not_rendered,
                    ..
                },
            ..
        }: &QuantizationSources<'_, TDecisionCodec>,
    ) -> Result<Vec<DecisionRowsRequest>, CudaCheckpointQuantizerError> {
        calibration
            .iter()
            .map(|LabelledDecisionRequest { request, .. }| {
                codec
                    .render_decision_rows(request)
                    .map(|RenderedRound { rows_request, .. }| rows_request)
                    .map_err(*record_not_rendered)
            })
            .collect()
    }

    fn compared_record<TDecisionCodec: DecisionCodec>(
        SourceCodec {
            codec,
            readouts_not_advanced,
            ..
        }: &SourceCodec<TDecisionCodec>,
        record_index: usize,
        LabelledDecisionRequest {
            request,
            expected_option_index_of_each_question,
        }: &LabelledDecisionRequest,
        pending_round: &TDecisionCodec::PendingRound,
        StreamedReadoutsOfRecord {
            reference,
            candidate,
        }: StreamedReadoutsOfRecord<'_>,
    ) -> Result<ComparedRecord, CudaCheckpointQuantizerError> {
        let question_scores_of = |readout_vectors: &[DecisionRowReadoutVectors]| {
            codec
                .advance(request, pending_round, readout_vectors)
                .map_err(*readouts_not_advanced)
                .and_then(|progress| {
                    progress.completed_question_scores().ok_or(
                        CudaCheckpointQuantizerError::DecisionNotCompletedInOneRound {
                            record_index,
                        },
                    )
                })
        };

        question_scores_of(reference).and_then(|reference_scores| {
            question_scores_of(candidate).map(|candidate_scores| ComparedRecord {
                expected_option_index_of_each_question: expected_option_index_of_each_question
                    .clone(),
                reference_scores,
                candidate_scores,
            })
        })
    }

    fn copied_files(
        files: &[CheckpointFile],
        source_paths: &CheckpointFilePaths,
        written: &TempDir,
    ) -> Result<(), CudaCheckpointQuantizerError> {
        files
            .iter()
            .filter(|CheckpointFile { role, .. }| *role != CheckpointFileRole::WeightsShard)
            .try_for_each(
                |&CheckpointFile {
                     path_in_checkpoint,
                     role,
                 }| {
                    source_paths
                        .single_path_for_role(role)
                        .map_err(
                            CudaCheckpointQuantizerError::SourceCheckpointRoleNotExactlyOneFile,
                        )
                        .and_then(|source_path| {
                            let path = written.path().join(path_in_checkpoint);

                            path.parent()
                                .map_or(Ok(()), fs::create_dir_all)
                                .and_then(|()| fs::copy(&source_path, &path).map(drop))
                                .map_err(|source| CudaCheckpointQuantizerError::FileNotCopied {
                                    source_path,
                                    path,
                                    source,
                                })
                        })
                },
            )
    }

    fn decision2_codec(
        variant: &dyn Decision2ModelVariant,
        source_paths: &CheckpointFilePaths,
        tokenizer: ModelTokenizer,
    ) -> Result<SourceCodec<Decision2DecisionCodec>, CudaCheckpointQuantizerError> {
        Decision2DecisionCodec::read(
            variant,
            &source_paths.paths_for_role(CheckpointFileRole::DecisionHead),
            &source_paths.paths_for_role(CheckpointFileRole::ScoreBias),
            tokenizer,
        )
        .map(|codec| SourceCodec {
            codec,
            record_not_rendered: CudaCheckpointQuantizerError::Decision2RecordNotRendered,
            readouts_not_advanced: CudaCheckpointQuantizerError::Decision2ReadoutsNotAdvanced,
        })
        .map_err(CudaCheckpointQuantizerError::Decision2CodecNotReadable)
    }

    fn kev_codec(
        variant: &dyn KevModelVariant,
        source_paths: &CheckpointFilePaths,
        tokenizer: ModelTokenizer,
    ) -> Result<SourceCodec<KevDecisionCodec>, CudaCheckpointQuantizerError> {
        source_paths
            .single_path_for_role(CheckpointFileRole::DecisionHead)
            .map_err(CudaCheckpointQuantizerError::SourceCheckpointRoleNotExactlyOneFile)
            .and_then(|head_path| {
                KevDecisionCodec::read(variant, &head_path, tokenizer)
                    .map(|codec| SourceCodec {
                        codec,
                        record_not_rendered: CudaCheckpointQuantizerError::KevRecordNotRendered,
                        readouts_not_advanced: CudaCheckpointQuantizerError::KevReadoutsNotAdvanced,
                    })
                    .map_err(CudaCheckpointQuantizerError::KevCodecNotReadable)
            })
    }

    fn labelled_records(
        records_paths: &CheckpointFilePaths,
        role: CheckpointFileRole,
    ) -> Result<Vec<LabelledDecisionRequest>, CudaCheckpointQuantizerError> {
        records_paths
            .single_path_for_role(role)
            .map_err(CudaCheckpointQuantizerError::DecisionRecordsNotLocated)
            .and_then(|path| {
                expressible_records_in_file(&path)
                    .map_err(CudaCheckpointQuantizerError::DecisionRecordsNotReadable)
            })
    }

    fn measured<TDecisionCodec: DecisionCodec>(
        &self,
        variant: &dyn ModelVariant,
        sources: &QuantizationSources<'_, TDecisionCodec>,
        directory: &TempDir,
    ) -> Result<QuantizationFidelity, CudaCheckpointQuantizerError> {
        Self::calibration_requests(sources).and_then(|calibration_requests| {
            Self::rendered_evaluation(&sources.source_codec, &sources.records.evaluation).and_then(
                |RenderedEvaluation {
                     rows_requests,
                     pending_rounds,
                 }| {
                    Self::whole_model_kv_page_sizes(sources)
                        .and_then(|kv_page_sizes| {
                            Self::on_device(|kernels, memory_budget_bytes| {
                                CudaActivationStoreOfRequests::gathered(
                                    &kernels,
                                    &sources.plan.source_layout.embedding,
                                    &sources.source_checkpoint,
                                    &[
                                        calibration_requests.as_slice(),
                                        &rows_requests,
                                        &rows_requests,
                                    ]
                                    .concat(),
                                )
                                .map_err(CudaCheckpointQuantizerError::ActivationStoreNotGathered)
                                .and_then(|CudaActivationStoreOfRequests { store, requests }| {
                                    let mut store_row_requests = requests.into_iter();
                                    let calibration: Vec<DecisionRowsRequest> = store_row_requests
                                        .by_ref()
                                        .take(calibration_requests.len())
                                        .collect();
                                    let quantized_evaluation: Vec<DecisionRowsRequest> =
                                        store_row_requests.by_ref().take(rows_requests.len()).collect();
                                    let reference_evaluation: Vec<DecisionRowsRequest> =
                                        store_row_requests.collect();

                                self.written(
                                    sources,
                                    QuantizationRequests {
                                        store: &store,
                                        calibration: &calibration,
                                        evaluation: &quantized_evaluation,
                                    },
                                    kv_page_sizes,
                                    kernels,
                                    memory_budget_bytes,
                                    directory,
                                )
                                .and_then(
                                    |CudaQuantizedShard {
                                         kernels,
                                         quantized_readout_vectors_of_each_evaluation_request:
                                             candidate,
                                     }| {
                                        self.reference_streamed(
                                            sources,
                                            &store,
                                            &reference_evaluation,
                                            kv_page_sizes.source,
                                            memory_budget_bytes,
                                            kernels,
                                        )
                                        .map(
                                            |CudaDecisionRowReadouts {
                                                 kernels,
                                                 readout_vectors_of_each_request: reference,
                                             }| {
                                                DeviceRun {
                                                    kernels,
                                                    output: StreamedReadouts {
                                                        reference,
                                                        candidate,
                                                    },
                                                }
                                            },
                                        )
                                    },
                                )
                                .and_then(|DeviceRun { kernels, output }| {
                                    store
                                        .released(kernels.device())
                                        .map_err(CudaCheckpointQuantizerError::ActivationStoreNotReleased)
                                        .map(|()| DeviceRun { kernels, output })
                                })
                                })
                            })
                        })
                        .and_then(|readouts| {
                            Self::measured_fidelity(
                                &sources.source_codec,
                                &sources.records.evaluation,
                                &pending_rounds,
                                &readouts,
                            )
                        })
                        .and_then(|fidelity| Self::reported(variant, fidelity).map(|()| fidelity))
                },
            )
        })
    }

    fn measured_fidelity<TDecisionCodec: DecisionCodec>(
        source_codec: &SourceCodec<TDecisionCodec>,
        evaluation_records: &[LabelledDecisionRequest],
        pending_rounds: &[TDecisionCodec::PendingRound],
        StreamedReadouts {
            reference,
            candidate,
        }: &StreamedReadouts,
    ) -> Result<QuantizationFidelity, CudaCheckpointQuantizerError> {
        evaluation_records
            .iter()
            .zip(pending_rounds)
            .zip(reference.iter().zip(candidate))
            .enumerate()
            .map(
                |(record_index, ((record, pending_round), (reference, candidate)))| {
                    Self::compared_record(
                        source_codec,
                        record_index,
                        record,
                        pending_round,
                        StreamedReadoutsOfRecord {
                            reference,
                            candidate,
                        },
                    )
                },
            )
            .collect::<Result<Vec<ComparedRecord>, CudaCheckpointQuantizerError>>()
            .and_then(|compared_records| {
                QuantizationFidelity::of_compared_records(&compared_records)
                    .map_err(CudaCheckpointQuantizerError::FidelityNotMeasured)
            })
    }

    fn moved(
        written: TempDir,
        checkpoint_directory: &Path,
    ) -> Result<(), CudaCheckpointQuantizerError> {
        fs::rename(written.path(), checkpoint_directory)
            .map_err(
                |source| CudaCheckpointQuantizerError::WrittenCheckpointNotMoved {
                    written: written.path().to_path_buf(),
                    checkpoint_directory: checkpoint_directory.to_path_buf(),
                    source,
                },
            )
            .map(|()| drop(written.keep()))
    }

    fn on_device<TOutput>(
        run: impl FnOnce(CudaKernels, u64) -> Result<DeviceRun<TOutput>, CudaCheckpointQuantizerError>,
    ) -> Result<TOutput, CudaCheckpointQuantizerError> {
        let supported_devices = SupportedDevices::default();

        CudaServingDevice::open(&supported_devices)
            .map_err(CudaCheckpointQuantizerError::DeviceNotOpened)
            .and_then(
                |CudaServingDevice {
                     kernels,
                     device_profile,
                 }| run(kernels, device_profile.memory_budget_bytes()),
            )
            .and_then(|DeviceRun { kernels, output }| {
                kernels
                    .unload()
                    .map_err(CudaCheckpointQuantizerError::KernelsNotUnloaded)
                    .and_then(|device| {
                        device
                            .close()
                            .map_err(CudaCheckpointQuantizerError::DeviceNotClosed)
                    })
                    .map(|()| output)
            })
    }

    fn quantized<TDecisionCodec: DecisionCodec>(
        &self,
        variant: &dyn ModelVariant,
        checkpoint: &QuantizedModelCheckpoint<'_>,
        checkpoint_directory: &Path,
        codec_of: impl FnOnce(
            &CheckpointFilePaths,
            ModelTokenizer,
        )
            -> Result<SourceCodec<TDecisionCodec>, CudaCheckpointQuantizerError>,
    ) -> Result<MeasuredQuantizedCheckpoint, CudaCheckpointQuantizerError> {
        Self::temporary_directory_beside(checkpoint_directory)
            .and_then(|directory| {
                Self::copied_files(&checkpoint.files, self.source_files, &directory)
                    .and_then(|()| self.sources(variant, checkpoint, codec_of))
                    .and_then(|sources| self.measured(variant, &sources, &directory))
                    .and_then(|fidelity| {
                        Self::moved(directory, checkpoint_directory).map(|()| fidelity)
                    })
            })
            .and_then(|fidelity| {
                CheckpointFilePaths::locate(
                    &ModelCheckpoint::Quantized(checkpoint.clone()),
                    &CheckpointLocation::Directory(checkpoint_directory.to_path_buf()),
                )
                .map_err(CudaCheckpointQuantizerError::QuantizedCheckpointNotLocated)
                .map(|file_paths| MeasuredQuantizedCheckpoint {
                    file_paths,
                    fidelity,
                })
            })
    }

    fn reference_streamed<TDecisionCodec: DecisionCodec>(
        &self,
        &QuantizationSources {
            variant,
            ref source_checkpoint,
            ref plan,
            ..
        }: &QuantizationSources<'_, TDecisionCodec>,
        store: &CudaActivationStore,
        rows_requests: &[DecisionRowsRequest],
        whole_model_bytes_per_kv_page: NonZeroU64,
        memory_budget_bytes: u64,
        kernels: CudaKernels,
    ) -> Result<CudaDecisionRowReadouts, CudaCheckpointQuantizerError> {
        CudaStreamedDecisionRows {
            variant,
            decoder_layout: &plan.source_layout,
            checkpoint: source_checkpoint,
            store,
            requests: rows_requests,
            whole_model_bytes_per_kv_page,
            memory_budget_bytes,
            interrupted: self.interrupted,
        }
        .readouts(kernels)
        .map_err(CudaCheckpointQuantizerError::ReferenceDecisionRowsNotStreamed)
    }

    fn rendered_evaluation<TDecisionCodec: DecisionCodec>(
        SourceCodec {
            codec,
            record_not_rendered,
            ..
        }: &SourceCodec<TDecisionCodec>,
        evaluation_records: &[LabelledDecisionRequest],
    ) -> Result<RenderedEvaluation<TDecisionCodec::PendingRound>, CudaCheckpointQuantizerError>
    {
        evaluation_records.iter().try_fold(
            RenderedEvaluation {
                rows_requests: Vec::with_capacity(evaluation_records.len()),
                pending_rounds: Vec::with_capacity(evaluation_records.len()),
            },
            |RenderedEvaluation {
                 mut rows_requests,
                 mut pending_rounds,
             },
             LabelledDecisionRequest { request, .. }| {
                codec
                    .render_decision_rows(request)
                    .map(
                        |RenderedRound {
                             rows_request,
                             pending_round,
                         }| {
                            rows_requests.push(rows_request);
                            pending_rounds.push(pending_round);

                            RenderedEvaluation {
                                rows_requests,
                                pending_rounds,
                            }
                        },
                    )
                    .map_err(*record_not_rendered)
            },
        )
    }

    fn reported(
        variant: &dyn ModelVariant,
        QuantizationFidelity {
            candidate_minus_reference_accuracy: AccuracyDifferenceInterval { lower, upper },
            question_count,
            changed_answer_count,
            largest_probability_difference,
        }: QuantizationFidelity,
    ) -> Result<(), CudaCheckpointQuantizerError> {
        writeln!(
            io::stdout(),
            "mist quantized {}: the accuracy difference to the published weights lies in [{lower:.4}, {upper:.4}] at 95 %, {changed_answer_count} of {question_count} answers changed, and the largest probability difference is {largest_probability_difference:.4}",
            variant.served_model_id()
        )
        .map_err(CudaCheckpointQuantizerError::FidelityNotReported)
    }

    fn sources<'sources, TDecisionCodec: DecisionCodec>(
        &self,
        variant: &'sources dyn ModelVariant,
        checkpoint: &'sources QuantizedModelCheckpoint<'sources>,
        codec_of: impl FnOnce(
            &CheckpointFilePaths,
            ModelTokenizer,
        )
            -> Result<SourceCodec<TDecisionCodec>, CudaCheckpointQuantizerError>,
    ) -> Result<QuantizationSources<'sources, TDecisionCodec>, CudaCheckpointQuantizerError> {
        Self::labelled_records(self.source_files, CheckpointFileRole::CalibrationRecords)
            .and_then(|calibration| {
                Self::labelled_records(self.source_files, CheckpointFileRole::EvaluationRecords)
                    .map(|evaluation| QuantizationRecords {
                        calibration,
                        evaluation,
                    })
            })
            .and_then(|records| {
                QuantizationPlan::of_architectures(
                    checkpoint.source_architecture,
                    variant.architecture(),
                )
                .map_err(CudaCheckpointQuantizerError::PlanNotDerived)
                .and_then(|plan| {
                    ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                        checkpoint.source_architecture,
                        &self
                            .source_files
                            .paths_for_role(CheckpointFileRole::WeightsShard),
                    )
                    .map_err(CudaCheckpointQuantizerError::SourceCheckpointNotValidated)
                    .and_then(|source_checkpoint| {
                        codec_of(self.source_files, self.tokenizer.clone()).map(|source_codec| {
                            QuantizationSources {
                                variant,
                                checkpoint,
                                source_checkpoint,
                                plan,
                                source_codec,
                                records,
                            }
                        })
                    })
                })
            })
    }

    fn temporary_directory_beside(
        checkpoint_directory: &Path,
    ) -> Result<TempDir, CudaCheckpointQuantizerError> {
        checkpoint_directory
            .try_exists()
            .map_err(
                |source| CudaCheckpointQuantizerError::CheckpointDirectoryNotInspectable {
                    path: checkpoint_directory.to_path_buf(),
                    source,
                },
            )
            .and_then(|exists| {
                if exists {
                    return Err(CudaCheckpointQuantizerError::CheckpointDirectoryExists {
                        path: checkpoint_directory.to_path_buf(),
                    });
                }

                checkpoint_directory.parent().ok_or_else(|| {
                    CudaCheckpointQuantizerError::CheckpointDirectoryWithoutParent {
                        path: checkpoint_directory.to_path_buf(),
                    }
                })
            })
            .and_then(|parent| {
                Builder::new()
                    .prefix(TEMPORARY_CHECKPOINT_DIRECTORY_PREFIX)
                    .tempdir_in(parent)
                    .map_err(
                        |source| CudaCheckpointQuantizerError::TemporaryDirectoryNotCreated {
                            parent: parent.to_path_buf(),
                            source,
                        },
                    )
            })
    }

    fn weights_shard(
        files: &[CheckpointFile],
    ) -> Result<CheckpointFile, CudaCheckpointQuantizerError> {
        let weights_shards: Vec<&CheckpointFile> = files
            .iter()
            .filter(|CheckpointFile { role, .. }| *role == CheckpointFileRole::WeightsShard)
            .collect();

        match weights_shards.as_slice() {
            [weights_shard] => Ok(**weights_shard),
            _ => Err(CudaCheckpointQuantizerError::WeightsShardNotExactlyOne {
                weights_shard_count: weights_shards.len(),
            }),
        }
    }

    fn whole_model_kv_page_sizes<TDecisionCodec: DecisionCodec>(
        &QuantizationSources {
            variant, ref plan, ..
        }: &QuantizationSources<'_, TDecisionCodec>,
    ) -> Result<WholeModelKvPageSizes, CudaCheckpointQuantizerError> {
        let max_context_tokens = variant.max_context_tokens();

        ReservedCudaBackend::whole_model_bytes_per_kv_page(&plan.source_layout, max_context_tokens)
            .map_err(CudaCheckpointQuantizerError::SourceKvPageNotSized)
            .and_then(|source| {
                ReservedCudaBackend::whole_model_bytes_per_kv_page(
                    &plan.target_layout,
                    max_context_tokens,
                )
                .map_err(CudaCheckpointQuantizerError::TargetKvPageNotSized)
                .map(|target| WholeModelKvPageSizes { source, target })
            })
    }

    fn written<TDecisionCodec: DecisionCodec>(
        &self,
        QuantizationSources {
            variant,
            checkpoint,
            source_checkpoint,
            plan,
            ..
        }: &QuantizationSources<'_, TDecisionCodec>,
        QuantizationRequests {
            store,
            calibration,
            evaluation,
        }: QuantizationRequests<'_>,
        WholeModelKvPageSizes { source, target }: WholeModelKvPageSizes,
        kernels: CudaKernels,
        memory_budget_bytes: u64,
        directory: &TempDir,
    ) -> Result<CudaQuantizedShard, CudaCheckpointQuantizerError> {
        Self::weights_shard(&checkpoint.files).and_then(
            |CheckpointFile {
                 path_in_checkpoint, ..
             }| {
                CudaShardQuantization {
                    plan,
                    source_checkpoint,
                    target_variant: *variant,
                    store,
                    calibration_requests: calibration,
                    evaluation_requests: evaluation,
                    source_whole_model_bytes_per_kv_page: source,
                    target_whole_model_bytes_per_kv_page: target,
                    output_shard_path: &directory.path().join(path_in_checkpoint),
                    memory_budget_bytes,
                    interrupted: self.interrupted,
                }
                .run(kernels)
                .map_err(CudaCheckpointQuantizerError::QuantizationNotRun)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::fs::Permissions;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;

    use tempfile::TempDir;

    use super::CudaCheckpointQuantizer;
    use crate::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;

    #[test]
    fn a_checkpoint_directory_without_a_parent_is_rejected() {
        assert!(matches!(
            CudaCheckpointQuantizer::temporary_directory_beside(Path::new("")),
            Err(CudaCheckpointQuantizerError::CheckpointDirectoryWithoutParent { path })
                if path.as_os_str().is_empty()
        ));
    }

    #[test]
    fn a_checkpoint_directory_in_an_unsearchable_directory_cannot_be_inspected() {
        let parent = TempDir::new().unwrap();
        let unsearchable = parent.path().join("unsearchable");
        let checkpoint_directory = unsearchable.join("checkpoint");

        fs::create_dir(&unsearchable).unwrap();
        fs::set_permissions(&unsearchable, Permissions::from_mode(0o000)).unwrap();

        let prepared = CudaCheckpointQuantizer::temporary_directory_beside(&checkpoint_directory);

        fs::set_permissions(&unsearchable, Permissions::from_mode(0o700)).unwrap();

        assert!(matches!(
            prepared,
            Err(CudaCheckpointQuantizerError::CheckpointDirectoryNotInspectable { path, .. })
                if path == checkpoint_directory
        ));
    }

    #[test]
    fn a_checkpoint_directory_in_a_read_only_directory_gets_no_temporary_directory() {
        let parent = TempDir::new().unwrap();
        let read_only = parent.path().join("read_only");

        fs::create_dir(&read_only).unwrap();
        fs::set_permissions(&read_only, Permissions::from_mode(0o500)).unwrap();

        let prepared =
            CudaCheckpointQuantizer::temporary_directory_beside(&read_only.join("checkpoint"));

        fs::set_permissions(&read_only, Permissions::from_mode(0o700)).unwrap();

        assert!(matches!(
            prepared,
            Err(CudaCheckpointQuantizerError::TemporaryDirectoryNotCreated { parent, .. })
                if parent == read_only
        ));
    }

    #[test]
    fn a_written_checkpoint_is_not_moved_over_a_directory_that_appeared_meanwhile() {
        let parent = TempDir::new().unwrap();
        let written = TempDir::new_in(parent.path()).unwrap();
        let written_path = written.path().to_path_buf();
        let checkpoint_directory = parent.path().join("checkpoint");

        fs::create_dir(&checkpoint_directory).unwrap();
        fs::write(checkpoint_directory.join("model.safetensors"), b"").unwrap();

        let moved = CudaCheckpointQuantizer::moved(written, &checkpoint_directory);

        assert!(
            matches!(
                &moved,
                Err(CudaCheckpointQuantizerError::WrittenCheckpointNotMoved {
                    written,
                    checkpoint_directory: target,
                    ..
                }) if *written == written_path && *target == checkpoint_directory
            ) && !written_path.exists(),
            "{moved:?}"
        );
    }

    #[test]
    fn a_quantized_checkpoint_without_a_weights_shard_is_rejected() {
        assert!(matches!(
            CudaCheckpointQuantizer::weights_shard(&[]),
            Err(CudaCheckpointQuantizerError::WeightsShardNotExactlyOne {
                weights_shard_count: 0
            })
        ));
    }
}
