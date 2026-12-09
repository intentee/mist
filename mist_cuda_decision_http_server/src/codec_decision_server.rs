use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;
use mist_cuda_warmed_up_engine_thread::ready_cuda_engine::ReadyCudaEngine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_over_engine_client::decision_gateway::DecisionGateway;
use mist_device_profile::device_profile::DeviceProfile;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_http_native_decision::native_decision_api::NativeDecisionApi;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_model_variant::model_variant::ModelVariant;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

use crate::codec_decision_readout::CodecDecisionReadout;
use crate::cuda_decision_server_error::CudaDecisionServerError;

pub struct CodecDecisionServer<'model, TDecisionCodec> {
    pub variant: &'model dyn ModelVariant,
    pub device_profile: &'model dyn DeviceProfile,
    pub model_weights: CudaModelWeights,
    pub tokenizer_json: TokenizerJson,
    pub decision_codec: TDecisionCodec,
    pub readout: CodecDecisionReadout,
    pub warmup_token_id: u32,
}

impl<TDecisionCodec> CodecDecisionServer<'_, TDecisionCodec>
where
    TDecisionCodec: DecisionCodec<Error: Send + Sync + 'static> + Send + Sync + 'static,
{
    /// # Errors
    ///
    /// Returns the [`CudaDecisionServerError`] of an engine that cannot be loaded or started.
    pub async fn start(
        self,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaDecisionServerError> {
        let Self {
            variant,
            device_profile,
            model_weights,
            tokenizer_json,
            decision_codec,
            readout,
            warmup_token_id,
        } = self;
        let logit_readout = readout.logit_readout();
        let warmup_row_readout = readout.warmup_row_readout();
        let hidden_state_readout = readout.hidden_state_readout();

        future::ready(
            LoadedCudaEngine::load(
                variant,
                device_profile,
                &model_weights,
                &tokenizer_json,
                kernels,
                logit_readout,
                &hidden_state_readout,
            )
            .map_err(CudaDecisionServerError::EngineNotLoaded),
        )
        .and_then(|loaded_engine| {
            ReadyCudaEngine::start(
                loaded_engine,
                Self::warmup(warmup_token_id, warmup_row_readout),
            )
            .map_err(CudaDecisionServerError::EngineNotStarted)
        })
        .map_ok(
            |ReadyCudaEngine {
                 status_router,
                 engine_thread,
                 token_byte_table: _,
             }| MistServer {
                router: status_router.merge(
                    NativeDecisionApi {
                        decision_gateway: DecisionGateway {
                            engine_client: engine_thread.client(),
                            decision_codec,
                        },
                    }
                    .into_router(),
                ),
                engine_thread,
            },
        )
        .await
    }

    fn warmup(
        warmup_token_id: u32,
        readout: DecisionRowReadout,
    ) -> EngineWarmup<LlguidanceTokenConstraint> {
        EngineWarmup::DecisionRows(DecisionRowsRequest {
            shared_prefix_token_ids: vec![warmup_token_id],
            first_row: DecisionRow {
                suffix_token_ids: vec![warmup_token_id],
                readout,
            },
            later_rows: Vec::new(),
        })
    }
}
