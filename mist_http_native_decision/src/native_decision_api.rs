use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::routing::post;

use mist_backend::backend::Backend;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_over_engine_client::decision_gateway::DecisionGateway;
use mist_decision_request::decision_request::DecisionRequest;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::native_decision_api_error::NativeDecisionApiError;
use crate::native_decision_request::NativeDecisionRequest;
use crate::native_decision_response::NativeDecisionResponse;

pub struct NativeDecisionApi<
    TBackend: Backend<Error: 'static>,
    TTokenConstraint: TokenConstraint,
    TDecisionCodec,
> {
    pub decision_gateway: DecisionGateway<TBackend, TTokenConstraint, TDecisionCodec>,
}

impl<TBackend, TTokenConstraint, TDecisionCodec>
    NativeDecisionApi<TBackend, TTokenConstraint, TDecisionCodec>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + Sync + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
    TDecisionCodec: DecisionCodec<Error: Send + Sync + 'static> + Send + Sync + 'static,
{
    pub fn into_router(self) -> Router {
        Router::new()
            .route("/v1/decide", post(Self::decide))
            .with_state(Arc::new(self))
    }

    async fn decide(
        State(native_decision_api): State<Arc<Self>>,
        payload: Result<Json<NativeDecisionRequest>, JsonRejection>,
    ) -> Result<Json<NativeDecisionResponse>, NativeDecisionApiError<TBackend, TDecisionCodec::Error>>
    {
        let Json(native_decision_request) =
            payload.map_err(NativeDecisionApiError::RequestBodyRejected)?;

        native_decision_api
            .decision_gateway
            .decide(&DecisionRequest::from(native_decision_request))
            .await
            .map(|question_scores| Json(NativeDecisionResponse { question_scores }))
            .map_err(NativeDecisionApiError::DecisionFailed)
    }
}
