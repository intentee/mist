use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelMemoryFootprintError {
    #[error("the memory footprint of the architecture does not fit in 64 bits")]
    ArithmeticOverflow,
    #[error("a KV page of the architecture holds zero bytes")]
    ZeroByteKvPage,
}
