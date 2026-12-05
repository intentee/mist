use std::fs;
use std::io;
use std::io::Write;
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use tempfile::Builder;
use tempfile::TempDir;

use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_checkpoint_file_paths::checkpoint_location::CheckpointLocation;
use mist_cuda_device_release_check::device_release_verified_after::device_release_verified_after;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_serving_device::cuda_serving_device::CudaServingDevice;
use mist_cuda_shard_quantization::cuda_evaluation_readouts::CudaEvaluationReadouts;
use mist_cuda_shard_quantization::cuda_kernels_and_evaluation_readouts::CudaKernelsAndEvaluationReadouts;
use mist_cuda_shard_quantization::cuda_shard_quantization::CudaShardQuantization;
use mist_cuda_single_layer_streaming::cuda_activation_store::CudaActivationStore;
use mist_cuda_single_layer_streaming::cuda_activation_store_of_requests::CudaActivationStoreOfRequests;
use mist_decision::decision_rendering_with_memoized_tokenization::DecisionRenderingWithMemoizedTokenization;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::question_scores::QuestionScores;
use mist_decision::rendered_round::RenderedRound;
use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_huggingface_checkpoint_pin::checkpoint_file::CheckpointFile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_kev_suite_records::expressible_labelled_requests_in_file::expressible_labelled_requests_in_file;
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
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::constants::TEMPORARY_CHECKPOINT_DIRECTORY_PREFIX;
use crate::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;
use crate::distinct_requests::DistinctRequests;
use crate::measured_quantized_checkpoint::MeasuredQuantizedCheckpoint;
use crate::quantizable_model::QuantizableModel;

struct DecisionCodecAndQuantizerErrorVariants<
    TDecisionCodec: DecisionRenderingWithMemoizedTokenization,
> {
    codec: TDecisionCodec,
    record_not_rendered: fn(TDecisionCodec::Error) -> CudaCheckpointQuantizerError,
    readouts_not_advanced: fn(TDecisionCodec::Error) -> CudaCheckpointQuantizerError,
}

struct QuantizationRecords {
    calibration: Vec<LabelledDecisionRequest>,
    evaluation: Vec<LabelledDecisionRequest>,
}

struct QuantizationInputs<'inputs, TDecisionCodec: DecisionRenderingWithMemoizedTokenization> {
    variant: &'inputs dyn ModelVariant,
    quantized_checkpoint: &'inputs QuantizedModelCheckpoint<'inputs>,
    source_checkpoint: ValidatedSafetensorsCheckpoint,
    plan: QuantizationPlan,
    step_capacity: CudaBackendStepCapacity,
    decision_codec_and_error_variants: DecisionCodecAndQuantizerErrorVariants<TDecisionCodec>,
    records: QuantizationRecords,
}

struct EvaluationRequestsWithPendingRounds<TPendingRound> {
    rows_requests: Vec<DecisionRowsRequest>,
    pending_rounds: Vec<TPendingRound>,
}

#[derive(Clone, Copy)]
struct QuantizationRequestsInActivationStore<'requests> {
    store: &'requests CudaActivationStore,
    calibration_requests: &'requests [DecisionRowsRequest],
    reference_evaluation_requests: &'requests [DecisionRowsRequest],
    quantized_evaluation_requests: &'requests [DecisionRowsRequest],
}

#[derive(Clone, Copy)]
struct WholeModelBytesPerKvPageOfSourceAndTarget {
    source: NonZeroU64,
    target: NonZeroU64,
}

struct DeviceRun<TOutput> {
    kernels: CudaKernels,
    output: TOutput,
}

#[derive(Clone, Copy)]
struct EvaluationReadoutsOfOneRequest<'request> {
    reference: &'request [DecisionRowReadoutVectors],
    quantized: &'request [DecisionRowReadoutVectors],
}

struct ScoresOfBothCheckpoints {
    reference: Vec<QuestionScores>,
    quantized: Vec<QuestionScores>,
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
    /// Returns the [`CudaCheckpointQuantizerError`] of a checkpoint directory that exists, of source files or decision records that are missing or not readable, of architectures that do not pair, of records the codec cannot render or decide in one round, of a device that cannot quantize or stream the published and the quantized decisions, or whose release cannot be verified after it, or of a fidelity that cannot be reported; a failed run leaves no directory behind.
    pub fn quantize(
        &self,
        checkpoint_directory: &Path,
    ) -> Result<MeasuredQuantizedCheckpoint, CudaCheckpointQuantizerError> {
        match self.model {
            QuantizableModel::Decision2 {
                variant,
                checkpoint: quantized_checkpoint,
            } => self.written_measured_and_moved_into_checkpoint_directory(
                *variant,
                quantized_checkpoint,
                checkpoint_directory,
                |source_paths, tokenizer| Self::decision2_codec(*variant, source_paths, tokenizer),
            ),
            QuantizableModel::Kev {
                variant,
                checkpoint: quantized_checkpoint,
            } => self.written_measured_and_moved_into_checkpoint_directory(
                *variant,
                quantized_checkpoint,
                checkpoint_directory,
                |source_paths, tokenizer| Self::kev_codec(*variant, source_paths, tokenizer),
            ),
        }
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
    ) -> Result<
        DecisionCodecAndQuantizerErrorVariants<Decision2DecisionCodec>,
        CudaCheckpointQuantizerError,
    > {
        Decision2DecisionCodec::read(
            variant,
            &source_paths.paths_for_role(CheckpointFileRole::DecisionHead),
            &source_paths.paths_for_role(CheckpointFileRole::ScoreBias),
            tokenizer,
        )
        .map(|codec| DecisionCodecAndQuantizerErrorVariants {
            codec,
            record_not_rendered: CudaCheckpointQuantizerError::Decision2RecordNotRendered,
            readouts_not_advanced: CudaCheckpointQuantizerError::Decision2ReadoutsNotAdvanced,
        })
        .map_err(CudaCheckpointQuantizerError::Decision2CodecNotReadable)
    }

    fn evaluation_requests_with_pending_rounds<
        TDecisionCodec: DecisionRenderingWithMemoizedTokenization,
    >(
        DecisionCodecAndQuantizerErrorVariants {
            codec,
            record_not_rendered,
            ..
        }: &DecisionCodecAndQuantizerErrorVariants<TDecisionCodec>,
        memoizing_tokenizer: &mut MemoizingTokenizer<'_>,
        distinct_decision_requests: &[&DecisionRequest],
    ) -> Result<
        EvaluationRequestsWithPendingRounds<TDecisionCodec::PendingRound>,
        CudaCheckpointQuantizerError,
    > {
        distinct_decision_requests.iter().try_fold(
            EvaluationRequestsWithPendingRounds {
                rows_requests: Vec::with_capacity(distinct_decision_requests.len()),
                pending_rounds: Vec::with_capacity(distinct_decision_requests.len()),
            },
            |EvaluationRequestsWithPendingRounds {
                 mut rows_requests,
                 mut pending_rounds,
             },
             request| {
                codec
                    .render_decision_rows_with_memoized_tokenization(memoizing_tokenizer, request)
                    .map(
                        |RenderedRound {
                             rows_request,
                             pending_round,
                         }| {
                            rows_requests.push(rows_request);
                            pending_rounds.push(pending_round);

                            EvaluationRequestsWithPendingRounds {
                                rows_requests,
                                pending_rounds,
                            }
                        },
                    )
                    .map_err(*record_not_rendered)
            },
        )
    }

    fn fidelity_written_to_standard_output(
        variant: &dyn ModelVariant,
        QuantizationFidelity {
            quantized_minus_reference_accuracy: AccuracyDifferenceInterval { lower, upper },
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

    fn kev_codec(
        variant: &dyn KevModelVariant,
        source_paths: &CheckpointFilePaths,
        tokenizer: ModelTokenizer,
    ) -> Result<
        DecisionCodecAndQuantizerErrorVariants<KevDecisionCodec>,
        CudaCheckpointQuantizerError,
    > {
        source_paths
            .single_path_for_role(CheckpointFileRole::DecisionHead)
            .map_err(CudaCheckpointQuantizerError::SourceCheckpointRoleNotExactlyOneFile)
            .and_then(|head_path| {
                KevDecisionCodec::read(variant, &head_path, tokenizer)
                    .map(|codec| DecisionCodecAndQuantizerErrorVariants {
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
                expressible_labelled_requests_in_file(&path)
                    .map_err(CudaCheckpointQuantizerError::DecisionRecordsNotReadable)
            })
    }

    fn measured_fidelity<TDecisionCodec: DecisionRenderingWithMemoizedTokenization>(
        decision_codec_and_error_variants: &DecisionCodecAndQuantizerErrorVariants<TDecisionCodec>,
        evaluation_records: &[LabelledDecisionRequest],
        DistinctRequests {
            requests: distinct_decision_requests,
            request_index_of_each_occurrence: decision_request_index_of_each_record,
        }: &DistinctRequests<&DecisionRequest>,
        pending_rounds: &[TDecisionCodec::PendingRound],
        rows_request_index_of_each_decision_request: &[usize],
        CudaEvaluationReadouts {
            reference_readout_vectors_of_each_request: reference,
            quantized_readout_vectors_of_each_request: quantized,
        }: &CudaEvaluationReadouts,
    ) -> Result<QuantizationFidelity, CudaCheckpointQuantizerError> {
        distinct_decision_requests
            .iter()
            .zip(pending_rounds)
            .zip(rows_request_index_of_each_decision_request)
            .enumerate()
            .map(
                |(decision_request_index, ((request, pending_round), &rows_request_index))| {
                    reference
                        .get(rows_request_index)
                        .zip(quantized.get(rows_request_index))
                        .ok_or(CudaCheckpointQuantizerError::EvaluationReadoutsMissing {
                            decision_request_index,
                            rows_request_index,
                        })
                        .and_then(|(reference, quantized)| {
                            Self::scores_of_both_checkpoints(
                                decision_codec_and_error_variants,
                                decision_request_index,
                                request,
                                pending_round,
                                EvaluationReadoutsOfOneRequest {
                                    reference,
                                    quantized,
                                },
                            )
                        })
                },
            )
            .collect::<Result<Vec<ScoresOfBothCheckpoints>, CudaCheckpointQuantizerError>>()
            .and_then(|scores_of_each_decision_request| {
                evaluation_records
                    .iter()
                    .zip(decision_request_index_of_each_record)
                    .enumerate()
                    .map(
                        |(
                            record_index,
                            (
                                LabelledDecisionRequest {
                                    expected_option_index_of_each_question,
                                    ..
                                },
                                &decision_request_index,
                            ),
                        )| {
                            scores_of_each_decision_request
                                .get(decision_request_index)
                                .ok_or(
                                    CudaCheckpointQuantizerError::ScoresOfEvaluationRecordMissing {
                                        record_index,
                                        decision_request_index,
                                    },
                                )
                                .map(
                                    |ScoresOfBothCheckpoints {
                                         reference,
                                         quantized,
                                     }| {
                                        ComparedRecord {
                                            expected_option_index_of_each_question:
                                                expected_option_index_of_each_question.clone(),
                                            reference_scores: reference.clone(),
                                            quantized_scores: quantized.clone(),
                                        }
                                    },
                                )
                        },
                    )
                    .collect::<Result<Vec<ComparedRecord>, CudaCheckpointQuantizerError>>()
            })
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
                 }| {
                    device_release_verified_after(
                        run(kernels, device_profile.memory_budget_bytes()).and_then(
                            |DeviceRun { kernels, output }| {
                                kernels
                                    .unload()
                                    .map_err(CudaCheckpointQuantizerError::KernelsNotUnloaded)
                                    .and_then(|device| {
                                        device
                                            .close()
                                            .map_err(CudaCheckpointQuantizerError::DeviceNotClosed)
                                    })
                                    .map(|()| output)
                            },
                        ),
                        CudaCheckpointQuantizerError::DeviceReleaseNotVerified,
                    )
                },
            )
    }

    fn quantization_inputs<'inputs, TDecisionCodec: DecisionRenderingWithMemoizedTokenization>(
        &self,
        variant: &'inputs dyn ModelVariant,
        quantized_checkpoint: &'inputs QuantizedModelCheckpoint<'inputs>,
        codec_of: impl FnOnce(
            &CheckpointFilePaths,
            ModelTokenizer,
        ) -> Result<
            DecisionCodecAndQuantizerErrorVariants<TDecisionCodec>,
            CudaCheckpointQuantizerError,
        >,
    ) -> Result<QuantizationInputs<'inputs, TDecisionCodec>, CudaCheckpointQuantizerError> {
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
                    quantized_checkpoint.source_architecture,
                    variant.architecture(),
                )
                .map_err(CudaCheckpointQuantizerError::PlanNotDerived)
                .and_then(|plan| {
                    CudaBackendStepCapacity::of_max_context_tokens(variant.max_context_tokens())
                        .map_err(CudaCheckpointQuantizerError::StepCapacityNotDerived)
                        .and_then(|step_capacity| {
                            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                                &plan.source_schemas,
                                &self
                                    .source_files
                                    .paths_for_role(CheckpointFileRole::WeightsShard),
                            )
                            .map_err(CudaCheckpointQuantizerError::SourceCheckpointNotValidated)
                            .and_then(|source_checkpoint| {
                                codec_of(self.source_files, self.tokenizer.clone()).map(
                                    |decision_codec_and_error_variants| QuantizationInputs {
                                        variant,
                                        quantized_checkpoint,
                                        source_checkpoint,
                                        plan,
                                        step_capacity,
                                        decision_codec_and_error_variants,
                                        records,
                                    },
                                )
                            })
                        })
                })
            })
    }

    fn rendered_calibration_requests<TDecisionCodec: DecisionRenderingWithMemoizedTokenization>(
        memoizing_tokenizer: &mut MemoizingTokenizer<'_>,
        QuantizationInputs {
            records: QuantizationRecords { calibration, .. },
            decision_codec_and_error_variants:
                DecisionCodecAndQuantizerErrorVariants {
                    codec,
                    record_not_rendered,
                    ..
                },
            ..
        }: &QuantizationInputs<'_, TDecisionCodec>,
    ) -> Result<Vec<DecisionRowsRequest>, CudaCheckpointQuantizerError> {
        calibration
            .iter()
            .map(|LabelledDecisionRequest { request, .. }| {
                codec
                    .render_decision_rows_with_memoized_tokenization(memoizing_tokenizer, request)
                    .map(|RenderedRound { rows_request, .. }| rows_request)
                    .map_err(*record_not_rendered)
            })
            .collect()
    }

    fn scores_of_both_checkpoints<TDecisionCodec: DecisionRenderingWithMemoizedTokenization>(
        DecisionCodecAndQuantizerErrorVariants {
            codec,
            readouts_not_advanced,
            ..
        }: &DecisionCodecAndQuantizerErrorVariants<TDecisionCodec>,
        decision_request_index: usize,
        request: &DecisionRequest,
        pending_round: &TDecisionCodec::PendingRound,
        EvaluationReadoutsOfOneRequest {
            reference,
            quantized,
        }: EvaluationReadoutsOfOneRequest<'_>,
    ) -> Result<ScoresOfBothCheckpoints, CudaCheckpointQuantizerError> {
        let question_scores_of = |readout_vectors: &[DecisionRowReadoutVectors]| {
            codec
                .advance(request, pending_round, readout_vectors)
                .map_err(*readouts_not_advanced)
                .and_then(|progress| {
                    progress.completed_question_scores().ok_or(
                        CudaCheckpointQuantizerError::DecisionNotCompletedInOneRound {
                            decision_request_index,
                        },
                    )
                })
        };

        question_scores_of(reference).and_then(|reference| {
            question_scores_of(quantized).map(|quantized| ScoresOfBothCheckpoints {
                reference,
                quantized,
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

    fn whole_model_bytes_per_kv_page_of_source_and_target<
        TDecisionCodec: DecisionRenderingWithMemoizedTokenization,
    >(
        QuantizationInputs {
            plan,
            step_capacity,
            ..
        }: &QuantizationInputs<'_, TDecisionCodec>,
    ) -> Result<WholeModelBytesPerKvPageOfSourceAndTarget, CudaCheckpointQuantizerError> {
        ReservedCudaBackend::whole_model_bytes_per_kv_page(
            &plan.source_layout,
            step_capacity.device,
        )
        .map_err(CudaCheckpointQuantizerError::SourceWholeModelKvPageNotSized)
        .and_then(|source| {
            ReservedCudaBackend::whole_model_bytes_per_kv_page(
                &plan.target_layout,
                step_capacity.device,
            )
            .map_err(CudaCheckpointQuantizerError::TargetWholeModelKvPageNotSized)
            .map(|target| WholeModelBytesPerKvPageOfSourceAndTarget { source, target })
        })
    }

    fn written_into_staging<TDecisionCodec: DecisionRenderingWithMemoizedTokenization>(
        &self,
        QuantizationInputs {
            variant,
            quantized_checkpoint,
            source_checkpoint,
            plan,
            step_capacity,
            ..
        }: &QuantizationInputs<'_, TDecisionCodec>,
        QuantizationRequestsInActivationStore {
            store,
            calibration_requests,
            reference_evaluation_requests,
            quantized_evaluation_requests,
        }: QuantizationRequestsInActivationStore<'_>,
        WholeModelBytesPerKvPageOfSourceAndTarget { source, target }: WholeModelBytesPerKvPageOfSourceAndTarget,
        kernels: CudaKernels,
        memory_budget_bytes: u64,
        staging_directory: &TempDir,
    ) -> Result<CudaKernelsAndEvaluationReadouts, CudaCheckpointQuantizerError> {
        Self::weights_shard(&quantized_checkpoint.files).and_then(
            |CheckpointFile {
                 path_in_checkpoint, ..
             }| {
                CudaShardQuantization {
                    plan,
                    source_checkpoint,
                    target_variant: *variant,
                    store,
                    calibration_requests,
                    reference_evaluation_requests,
                    quantized_evaluation_requests,
                    source_whole_model_bytes_per_kv_page: source,
                    target_whole_model_bytes_per_kv_page: target,
                    step_capacity: *step_capacity,
                    output_shard_path: &staging_directory.path().join(path_in_checkpoint),
                    memory_budget_bytes,
                    interrupted: self.interrupted,
                }
                .quantize_and_read_out_evaluation_requests(kernels)
                .map_err(CudaCheckpointQuantizerError::QuantizationNotRun)
            },
        )
    }

    fn written_into_staging_and_measured<
        TDecisionCodec: DecisionRenderingWithMemoizedTokenization,
    >(
        &self,
        variant: &dyn ModelVariant,
        inputs: &QuantizationInputs<'_, TDecisionCodec>,
        staging_directory: &TempDir,
    ) -> Result<QuantizationFidelity, CudaCheckpointQuantizerError> {
        let mut memoizing_tokenizer = inputs
            .decision_codec_and_error_variants
            .codec
            .new_memoizing_tokenizer();

        let distinct_decision_requests = DistinctRequests::deduplicated(
            inputs
                .records
                .evaluation
                .iter()
                .map(|LabelledDecisionRequest { request, .. }| request)
                .collect(),
        );

        Self::rendered_calibration_requests(&mut memoizing_tokenizer, inputs).and_then(|calibration_requests| {
            Self::evaluation_requests_with_pending_rounds(
                &inputs.decision_codec_and_error_variants,
                &mut memoizing_tokenizer,
                &distinct_decision_requests.requests,
            )
            .and_then(
                |EvaluationRequestsWithPendingRounds {
                     rows_requests,
                     pending_rounds,
                 }| {
                    let DistinctRequests {
                        requests: distinct_rows_requests,
                        request_index_of_each_occurrence: rows_request_index_of_each_decision_request,
                    } = DistinctRequests::deduplicated(rows_requests);

                    Self::whole_model_bytes_per_kv_page_of_source_and_target(inputs)
                        .and_then(|whole_model_bytes_per_kv_page| {
                            Self::on_device(|kernels, memory_budget_bytes| {
                                CudaActivationStoreOfRequests::gathered(
                                    &kernels,
                                    &inputs.plan.source_layout.embedding,
                                    &inputs.source_checkpoint,
                                    &[
                                        calibration_requests.as_slice(),
                                        &distinct_rows_requests,
                                        &distinct_rows_requests,
                                    ]
                                    .concat(),
                                )
                                .map_err(CudaCheckpointQuantizerError::ActivationStoreNotGathered)
                                .and_then(|CudaActivationStoreOfRequests {
                                         store,
                                         store_row_requests,
                                     }| {
                                    let mut store_row_requests = store_row_requests.into_iter();
                                    let calibration: Vec<DecisionRowsRequest> = store_row_requests
                                        .by_ref()
                                        .take(calibration_requests.len())
                                        .collect();
                                    let reference_evaluation: Vec<DecisionRowsRequest> =
                                        store_row_requests.by_ref().take(distinct_rows_requests.len()).collect();
                                    let quantized_evaluation: Vec<DecisionRowsRequest> =
                                        store_row_requests.collect();

                                self.written_into_staging(
                                    inputs,
                                    QuantizationRequestsInActivationStore {
                                        store: &store,
                                        calibration_requests: &calibration,
                                        reference_evaluation_requests: &reference_evaluation,
                                        quantized_evaluation_requests: &quantized_evaluation,
                                    },
                                    whole_model_bytes_per_kv_page,
                                    kernels,
                                    memory_budget_bytes,
                                    staging_directory,
                                )
                                .map(
                                    |CudaKernelsAndEvaluationReadouts {
                                         kernels,
                                         evaluation_readouts,
                                     }| DeviceRun {
                                        kernels,
                                        output: evaluation_readouts,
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
                                &inputs.decision_codec_and_error_variants,
                                &inputs.records.evaluation,
                                &distinct_decision_requests,
                                &pending_rounds,
                                &rows_request_index_of_each_decision_request,
                                &readouts,
                            )
                        })
                        .and_then(|fidelity| Self::fidelity_written_to_standard_output(variant, fidelity).map(|()| fidelity))
                },
            )
        })
    }

    fn written_measured_and_moved_into_checkpoint_directory<
        TDecisionCodec: DecisionRenderingWithMemoizedTokenization,
    >(
        &self,
        variant: &dyn ModelVariant,
        quantized_checkpoint: &QuantizedModelCheckpoint<'_>,
        checkpoint_directory: &Path,
        codec_of: impl FnOnce(
            &CheckpointFilePaths,
            ModelTokenizer,
        ) -> Result<
            DecisionCodecAndQuantizerErrorVariants<TDecisionCodec>,
            CudaCheckpointQuantizerError,
        >,
    ) -> Result<MeasuredQuantizedCheckpoint, CudaCheckpointQuantizerError> {
        Self::temporary_directory_beside(checkpoint_directory)
            .and_then(|staging_directory| {
                Self::copied_files(
                    &quantized_checkpoint.files,
                    self.source_files,
                    &staging_directory,
                )
                .and_then(|()| self.quantization_inputs(variant, quantized_checkpoint, codec_of))
                .and_then(|inputs| {
                    self.written_into_staging_and_measured(variant, &inputs, &staging_directory)
                })
                .and_then(|fidelity| {
                    Self::moved(staging_directory, checkpoint_directory).map(|()| fidelity)
                })
            })
            .and_then(|fidelity| {
                CheckpointFilePaths::locate(
                    &ModelCheckpoint::Quantized(quantized_checkpoint.clone()),
                    &CheckpointLocation::Directory(checkpoint_directory.to_path_buf()),
                )
                .map_err(CudaCheckpointQuantizerError::QuantizedCheckpointNotLocated)
                .map(|file_paths| MeasuredQuantizedCheckpoint {
                    file_paths,
                    fidelity,
                })
            })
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
