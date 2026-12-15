use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend::backend::Backend;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_continuous_batching_engine::decision_scheduling_policy::DecisionSchedulingPolicy;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::ready_cuda_engine_error::ReadyCudaEngineError;

pub struct ReadyCudaEngine {
    pub engine_thread: EngineThread<Qwen4CudaBackend, LlguidanceTokenConstraint>,
    pub capacity_plan: CapacityPlan,
    pub token_byte_table: TokenByteTable,
}

impl ReadyCudaEngine {
    /// # Errors
    ///
    /// Returns the [`ReadyCudaEngineError`] of an engine that cannot be planned, built or started, or of an engine that stops while it warms up.
    pub async fn start(
        LoadedCudaEngine {
            backend,
            capacity_plan,
            token_byte_table,
        }: LoadedCudaEngine,
        warmup: EngineWarmup<LlguidanceTokenConstraint>,
        decision_scheduling_policy: DecisionSchedulingPolicy,
    ) -> Result<Self, ReadyCudaEngineError> {
        future::ready(
            InferenceEnginePlan::new(&capacity_plan, &backend.profile())
                .map_err(ReadyCudaEngineError::InferenceEngineNotPlanned)
                .map(|engine_plan| {
                    engine_plan.with_decision_scheduling_policy(decision_scheduling_policy)
                })
                .and_then(|engine_plan| {
                    InferenceEngine::new(backend, &engine_plan)
                        .map_err(ReadyCudaEngineError::InferenceEngineNotBuildable)
                })
                .and_then(|engine| {
                    EngineThread::start(engine, warmup)
                        .map_err(ReadyCudaEngineError::ThreadNotStartable)
                }),
        )
        .and_then(|engine_thread| {
            engine_thread
                .until_ready()
                .map_err(ReadyCudaEngineError::StoppedWhileWarmingUp)
        })
        .map_ok(|engine_thread| Self {
            engine_thread,
            capacity_plan,
            token_byte_table,
        })
        .await
    }
}
