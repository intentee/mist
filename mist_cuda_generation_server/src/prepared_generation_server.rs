use std::collections::BTreeSet;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

pub struct PreparedGenerationServer {
    pub engine_driver: EngineDriver<CudaBackend, LlguidanceTokenConstraint>,
    pub capacity_plan: CapacityPlan,
    pub model_tokenizer: ModelTokenizer,
    pub end_of_generation_token_ids: BTreeSet<u32>,
    pub token_byte_table: TokenByteTable,
    pub token_constraint_compiler: LlguidanceTokenConstraintFactory,
}
