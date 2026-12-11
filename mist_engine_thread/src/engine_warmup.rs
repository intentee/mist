use mist_continuous_batching_engine::generation_request::GenerationRequest;

pub enum EngineWarmup<TTokenConstraint> {
    Generation(GenerationRequest<TTokenConstraint>),
}
