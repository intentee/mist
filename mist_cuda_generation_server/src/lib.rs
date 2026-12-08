#[cfg(feature = "cuda")]
pub mod cuda_generation_server;
#[cfg(feature = "cuda")]
pub mod cuda_generation_server_error;
#[cfg(feature = "cuda")]
mod generation_vocabulary;
#[cfg(feature = "cuda")]
mod prepared_generation_server;
