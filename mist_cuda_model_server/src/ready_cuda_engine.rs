use axum::Router;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

pub struct ReadyCudaEngine {
    pub status_router: Router,
    pub engine_driver: EngineDriver<CudaBackend, LlguidanceTokenConstraint>,
    pub token_byte_table: TokenByteTable,
}
