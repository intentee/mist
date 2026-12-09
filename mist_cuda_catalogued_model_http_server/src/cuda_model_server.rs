use mist_cuda_decision_http_server::cuda_decision_server::CudaDecisionServer;
use mist_cuda_generation_http_server::cuda_generation_server::CudaGenerationServer;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_device_profile::device_profile::DeviceProfile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
use mist_supported_models::supported_model::SupportedModel;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::cuda_model_server_error::CudaModelServerError;
use crate::started_cuda_model_server::StartedCudaModelServer;

pub struct CudaModelServer<'model> {
    pub supported_model: &'model SupportedModel,
    pub device_profile: &'model dyn DeviceProfile,
    pub checkpoint_file_paths: CheckpointFilePaths,
    pub tokenizer: OpenedTokenizer,
}

impl CudaModelServer<'_> {
    /// # Errors
    ///
    /// Returns [`CudaModelServerError::GenerationServerNotStarted`] or [`CudaModelServerError::DecisionServerNotStarted`] with the reason the model's server cannot start.
    pub async fn start(
        self,
        kernels: KernelFamilies,
    ) -> Result<StartedCudaModelServer, CudaModelServerError> {
        let Self {
            supported_model,
            device_profile,
            checkpoint_file_paths,
            tokenizer,
        } = self;
        let decision_server = |tokenizer| CudaDecisionServer {
            device_profile,
            checkpoint_file_paths: &checkpoint_file_paths,
            tokenizer,
        };

        match supported_model {
            SupportedModel::Clef(variant) => decision_server(tokenizer)
                .start_clef(variant.as_ref(), kernels)
                .await
                .map_err(Box::new)
                .map_err(CudaModelServerError::DecisionServerNotStarted),
            SupportedModel::Decision2(variant) => decision_server(tokenizer)
                .start_decision2(variant.as_ref(), kernels)
                .await
                .map_err(Box::new)
                .map_err(CudaModelServerError::DecisionServerNotStarted),
            SupportedModel::Generation(variant) => CudaGenerationServer {
                variant: variant.as_ref(),
                device_profile,
                weight_shard_paths: checkpoint_file_paths
                    .paths_for_role(CheckpointFileRole::WeightsShard),
                tokenizer,
            }
            .start(kernels)
            .await
            .map_err(Box::new)
            .map_err(CudaModelServerError::GenerationServerNotStarted),
            SupportedModel::Kev(variant) => decision_server(tokenizer)
                .start_kev(variant.as_ref(), kernels)
                .await
                .map_err(Box::new)
                .map_err(CudaModelServerError::DecisionServerNotStarted),
            SupportedModel::OpenJev(variant) => decision_server(tokenizer)
                .start_openjev(variant.as_ref(), kernels)
                .await
                .map_err(Box::new)
                .map_err(CudaModelServerError::DecisionServerNotStarted),
        }
        .map(StartedCudaModelServer::new)
    }
}
