use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_decision::decision_codec::DecisionCodec;
use mist_decision_gateway::decision_gateway::DecisionGateway;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_device_profile::device_profile::DeviceProfile;
use mist_engine_driver::engine_warmup::EngineWarmup;
use mist_http_native_decision::native_decision_api::NativeDecisionApi;
use mist_model_variant::model_variant::ModelVariant;
use mist_server::mist_server::MistServer;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::cuda_model_server_error::CudaModelServerError;
use crate::loaded_cuda_engine::LoadedCudaEngine;
use crate::ready_cuda_engine::ReadyCudaEngine;

pub struct CudaDecisionServer<'variant, TDecisionCodec> {
    pub variant: &'variant dyn ModelVariant,
    pub device_profile: &'variant dyn DeviceProfile,
    pub model_weights: CudaModelWeights,
    pub tokenizer_json: TokenizerJson,
    pub decision_codec: TDecisionCodec,
    pub hidden_state_readout: CudaHiddenStateReadout,
}

impl<TDecisionCodec> CudaDecisionServer<'_, TDecisionCodec>
where
    TDecisionCodec: DecisionCodec<Error: Send + Sync + 'static> + Send + Sync + 'static,
{
    /// # Errors
    ///
    /// Returns the [`CudaModelServerError`] of a capacity plan, backend, vocabulary or engine that cannot be set up, or of an engine that does not become ready.
    pub async fn start(
        self,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaModelServerError> {
        let Self {
            variant,
            device_profile,
            model_weights,
            tokenizer_json,
            decision_codec,
            hidden_state_readout,
        } = self;

        future::ready(
            LoadedCudaEngine::load(
                variant,
                device_profile,
                &model_weights,
                &tokenizer_json,
                kernels,
                CudaLogitReadout::Disabled,
                &hidden_state_readout,
            )
            .and_then(|loaded_engine| {
                Self::warmup(&loaded_engine.token_byte_table)
                    .map(|warmup| loaded_engine.start(warmup))
            }),
        )
        .and_then(|started_engine| started_engine)
        .map_ok(
            |ReadyCudaEngine {
                 status_router,
                 engine_driver,
                 token_byte_table: _,
             }| MistServer {
                router: status_router.merge(
                    NativeDecisionApi {
                        decision_gateway: DecisionGateway {
                            engine_client: engine_driver.client(),
                            decision_codec,
                        },
                    }
                    .into_router(),
                ),
                engine_driver,
            },
        )
        .await
    }

    fn warmup(
        token_byte_table: &TokenByteTable,
    ) -> Result<EngineWarmup<LlguidanceTokenConstraint>, CudaModelServerError> {
        token_byte_table
            .lowest_vocabulary_token_id()
            .map(|token_id| {
                EngineWarmup::DecisionRows(DecisionRowsRequest {
                    shared_prefix_token_ids: vec![token_id],
                    first_row: DecisionRow {
                        suffix_token_ids: vec![token_id],
                        readout: DecisionRowReadout::FinalHiddenStates {
                            suffix_token_offsets: vec![0],
                        },
                    },
                    later_rows: Vec::new(),
                })
            })
            .ok_or(CudaModelServerError::VocabularyHoldsNoToken)
    }
}
