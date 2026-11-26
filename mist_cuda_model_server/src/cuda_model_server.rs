use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_decision::decision_codec::DecisionCodec;
use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_device_profile::device_profile::DeviceProfile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant::model_variant::ModelVariant;
use mist_server::mist_server::MistServer;
use mist_supported_models::supported_model::SupportedModel;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::checkpoint_file_paths::CheckpointFilePaths;
use crate::cuda_decision_server::CudaDecisionServer;
use crate::cuda_generation_server::CudaGenerationServer;
use crate::cuda_model_server_error::CudaModelServerError;
use crate::engine_checkpoint_files::EngineCheckpointFiles;

pub struct CudaModelServer<'model> {
    pub supported_model: &'model SupportedModel,
    pub device_profile: &'model dyn DeviceProfile,
    pub checkpoint_file_paths: CheckpointFilePaths,
}

impl CudaModelServer<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaModelServerError`] of checkpoint files that do not hold one tokenizer, of a decision codec, tokenizer, capacity plan, backend or engine that cannot be set up, or of an engine that does not become ready.
    pub async fn start(
        self,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaModelServerError> {
        let Self {
            supported_model,
            device_profile,
            checkpoint_file_paths,
        } = self;

        Self::started(
            supported_model,
            device_profile,
            checkpoint_file_paths,
            kernels,
        )
        .await
    }

    fn clef_codec(
        variant: &dyn ClefModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        EngineCheckpointFiles {
            weight_shard_paths,
            tokenizer_path,
        }: &EngineCheckpointFiles,
    ) -> Result<ClefDecisionCodec, CudaModelServerError> {
        ClefDecisionCodec::read(
            variant,
            weight_shard_paths,
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
            tokenizer_path,
        )
        .map_err(CudaModelServerError::ClefCodecNotReadable)
    }

    fn decision2_codec(
        variant: &dyn Decision2ModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        EngineCheckpointFiles { tokenizer_path, .. }: &EngineCheckpointFiles,
    ) -> Result<Decision2DecisionCodec, CudaModelServerError> {
        Decision2DecisionCodec::read(
            variant,
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::ScoreBias),
            tokenizer_path,
        )
        .map_err(CudaModelServerError::Decision2CodecNotReadable)
    }

    async fn decision_started<TDecisionCodec>(
        variant: &dyn ModelVariant,
        device_profile: &dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        kernels: CudaKernels,
        decision_codec_of: impl FnOnce(
            &EngineCheckpointFiles,
        ) -> Result<TDecisionCodec, CudaModelServerError>,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaModelServerError>
    where
        TDecisionCodec: DecisionCodec<Error: Send + Sync + 'static> + Send + Sync + 'static,
    {
        future::ready(checkpoint_file_paths.engine_checkpoint_files().and_then(
            |checkpoint_files| {
                decision_codec_of(&checkpoint_files).map(|decision_codec| CudaDecisionServer {
                    variant,
                    device_profile,
                    checkpoint_files,
                    decision_codec,
                })
            },
        ))
        .and_then(|decision_server| decision_server.start(kernels))
        .await
    }

    async fn started(
        supported_model: &SupportedModel,
        device_profile: &dyn DeviceProfile,
        checkpoint_file_paths: CheckpointFilePaths,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaModelServerError> {
        match supported_model {
            SupportedModel::Clef(variant) => {
                Self::decision_started(
                    variant.as_ref(),
                    device_profile,
                    &checkpoint_file_paths,
                    kernels,
                    |checkpoint_files| {
                        Self::clef_codec(variant.as_ref(), &checkpoint_file_paths, checkpoint_files)
                    },
                )
                .await
            }
            SupportedModel::Decision(variant) => {
                Err(CudaModelServerError::DecisionFamilyNotServable {
                    served_model_id: variant.served_model_id(),
                })
            }
            SupportedModel::Decision2(variant) => {
                Self::decision_started(
                    variant.as_ref(),
                    device_profile,
                    &checkpoint_file_paths,
                    kernels,
                    |checkpoint_files| {
                        Self::decision2_codec(
                            variant.as_ref(),
                            &checkpoint_file_paths,
                            checkpoint_files,
                        )
                    },
                )
                .await
            }
            SupportedModel::Generation(variant) => {
                future::ready(checkpoint_file_paths.engine_checkpoint_files().map(
                    |checkpoint_files| CudaGenerationServer {
                        variant: variant.as_ref(),
                        device_profile,
                        checkpoint_files,
                    },
                ))
                .and_then(|generation_server| generation_server.start(kernels))
                .await
            }
        }
    }
}
