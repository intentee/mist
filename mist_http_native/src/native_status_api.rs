use std::future;
use std::future::Ready;
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::HeaderValue;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::routing::get;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::engine_occupancy::EngineOccupancy;
use mist_engine_client::engine_client::EngineClient;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_kv_memory::kv_memory_occupancy::KvMemoryOccupancy;
use mist_serving_capacity_plan::capacity_plan_json::CapacityPlanJson;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::gauge_metric::GaugeMetric;
use crate::native_readiness_report::NativeReadinessReport;
use crate::native_status_api_error::NativeStatusApiError;

/// The media type of JSON text, registered by RFC 8259, section 11.
const JSON_MEDIA_TYPE: &str = "application/json";

pub struct NativeStatusApi<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint> {
    pub engine_client: EngineClient<TBackend, TTokenConstraint>,
    pub capacity_plan_json: CapacityPlanJson,
}

impl<TBackend, TTokenConstraint> NativeStatusApi<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    pub fn into_router(self) -> Router {
        Router::new()
            .route("/v1/capacity", get(Self::capacity))
            .route("/v1/health", get(Self::health))
            .route("/v1/metrics", get(Self::metrics))
            .route("/v1/occupancy", get(Self::occupancy))
            .with_state(Arc::new(self))
    }

    fn capacity(State(native_status_api): State<Arc<Self>>) -> Ready<Response> {
        future::ready(
            (
                [(CONTENT_TYPE, HeaderValue::from_static(JSON_MEDIA_TYPE))],
                native_status_api.capacity_plan_json.text().to_owned(),
            )
                .into_response(),
        )
    }

    fn health(State(native_status_api): State<Arc<Self>>) -> Ready<Response> {
        let readiness = native_status_api.engine_client.readiness();
        let status_code = if readiness == EngineReadiness::Ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };

        future::ready((status_code, Json(NativeReadinessReport { readiness })).into_response())
    }

    async fn metrics(
        State(native_status_api): State<Arc<Self>>,
    ) -> Result<String, NativeStatusApiError<TBackend>> {
        native_status_api
            .engine_client
            .occupancy()
            .await
            .map(
                |EngineOccupancy {
                     kv_memory:
                         KvMemoryOccupancy {
                             unreserved_kv_pages,
                             evictable_kv_pages,
                             unreserved_sequence_slots,
                         },
                     queued_requests,
                     queued_completion_requests,
                     queued_decision_requests,
                     admitted_generations,
                     admitted_completion_generations,
                     admitted_decision_generations,
                 }| {
                    [
                        GaugeMetric {
                            metric_name: "mist_unreserved_kv_pages",
                            value: unreserved_kv_pages,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_evictable_kv_pages",
                            value: evictable_kv_pages,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_unreserved_sequence_slots",
                            value: unreserved_sequence_slots,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_queued_requests",
                            value: queued_requests,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_queued_completion_requests",
                            value: queued_completion_requests,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_queued_decision_requests",
                            value: queued_decision_requests,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_admitted_generations",
                            value: admitted_generations,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_admitted_completion_generations",
                            value: admitted_completion_generations,
                        }
                        .to_string(),
                        GaugeMetric {
                            metric_name: "mist_admitted_decision_generations",
                            value: admitted_decision_generations,
                        }
                        .to_string(),
                    ]
                    .concat()
                },
            )
            .map_err(NativeStatusApiError::OccupancyNotReported)
    }

    async fn occupancy(
        State(native_status_api): State<Arc<Self>>,
    ) -> Result<Response, NativeStatusApiError<TBackend>> {
        native_status_api
            .engine_client
            .occupancy()
            .await
            .map(|occupancy| Json(occupancy).into_response())
            .map_err(NativeStatusApiError::OccupancyNotReported)
    }
}
