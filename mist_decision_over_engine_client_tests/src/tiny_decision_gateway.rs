use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_over_engine_client::decision_gateway::DecisionGateway;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_synchronous_decision_test_driver::tiny_decision_engine::TinyDecisionEngine;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::tiny_decision_gateway_error::TinyDecisionGatewayError;

pub struct TinyDecisionGateway<TDecisionCodec> {
    pub engine_thread: EngineThread<ReferenceBackend, LlguidanceTokenConstraint>,
    pub decision_gateway:
        DecisionGateway<ReferenceBackend, LlguidanceTokenConstraint, TDecisionCodec>,
}

impl<TDecisionCodec: DecisionCodec> TinyDecisionGateway<TDecisionCodec> {
    /// # Errors
    ///
    /// Returns the [`TinyDecisionGatewayError`] of a tiny decision engine whose engine thread cannot be started.
    pub async fn start(
        TinyDecisionEngine {
            engine,
            decision_codec,
        }: TinyDecisionEngine<TDecisionCodec>,
    ) -> Result<Self, TinyDecisionGatewayError> {
        let engine_thread = EngineThread::start(
            engine,
            EngineWarmup::DecisionRows(DecisionRowsRequest {
                shared_prefix_token_ids: vec![1],
                first_row: DecisionRow {
                    suffix_token_ids: vec![2],
                    readout: DecisionRowReadout::FinalHiddenStates {
                        row_token_offsets: vec![1],
                    },
                },
                later_rows: Vec::new(),
            }),
        )
        .map_err(TinyDecisionGatewayError::EngineThreadNotStartable)?
        .until_ready()
        .await
        .map_err(TinyDecisionGatewayError::EngineThreadNotReady)?;
        let engine_client = engine_thread.client();

        Ok(Self {
            engine_thread,
            decision_gateway: DecisionGateway {
                engine_client,
                decision_codec,
            },
        })
    }
}
