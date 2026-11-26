use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TopKTopPSamplerError {
    #[error("the temperature {temperature} is not a positive finite number")]
    TemperatureOutOfRange { temperature: f64 },
    #[error("top_k does not fit in memory-sized integers")]
    TopKExceedsUsize(#[source] TryFromIntError),
    #[error("top_p {top_p} is not greater than 0 and at most 1")]
    TopPOutOfRange { top_p: f64 },
}
