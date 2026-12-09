use axum::Router;
use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_http_native::native_status_api::NativeStatusApi;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::ready_cuda_engine_error::ReadyCudaEngineError;

pub struct ReadyCudaEngine {
    pub status_router: Router,
    pub engine_thread: EngineThread<CudaBackend, LlguidanceTokenConstraint>,
    pub token_byte_table: TokenByteTable,
}

impl ReadyCudaEngine {
    /// # Errors
    ///
    /// Returns the [`ReadyCudaEngineError`] of a capacity plan that cannot be serialized, of an engine that cannot be planned, built or started, or of an engine that stops while it warms up.
    pub async fn start(
        LoadedCudaEngine {
            backend,
            capacity_plan,
            token_byte_table,
        }: LoadedCudaEngine,
        warmup: EngineWarmup<LlguidanceTokenConstraint>,
    ) -> Result<Self, ReadyCudaEngineError> {
        future::ready(
            capacity_plan
                .json()
                .map_err(ReadyCudaEngineError::CapacityPlanNotSerializable),
        )
        .and_then(|capacity_plan_json| {
            future::ready(
                InferenceEnginePlan::new(&capacity_plan, &backend.profile())
                    .map_err(ReadyCudaEngineError::EngineNotPlanned)
                    .and_then(|engine_plan| {
                        InferenceEngine::new(backend, &engine_plan)
                            .map_err(ReadyCudaEngineError::EngineNotBuildable)
                    })
                    .and_then(|engine| {
                        EngineThread::start(engine, warmup)
                            .map_err(ReadyCudaEngineError::EngineThreadNotStartable)
                    }),
            )
            .and_then(|engine_thread| {
                engine_thread
                    .until_ready()
                    .map_err(ReadyCudaEngineError::EngineStoppedWhileWarmingUp)
            })
            .map_ok(|engine_thread| Self {
                status_router: NativeStatusApi {
                    engine_client: engine_thread.client(),
                    capacity_plan_json,
                }
                .into_router(),
                engine_thread,
                token_byte_table,
            })
        })
        .await
    }
}
