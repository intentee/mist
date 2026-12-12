use std::io;
use std::num::ParseIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum HostMemoryProbeError {
    #[error("available host memory ({available_bytes} B) is below required {required_bytes} B")]
    AvailableMemoryBelowBudget {
        available_bytes: u64,
        required_bytes: u64,
    },
    #[error("host memory field `{field}` overflows u64 bytes")]
    ByteCountOverflow { field: &'static str },
    #[error("host memory field `{field}` integer cannot be parsed")]
    InvalidFieldInteger {
        field: &'static str,
        #[source]
        source: ParseIntError,
    },
    #[error("host memory field `{field}` has an invalid value or unit")]
    InvalidFieldValue { field: &'static str },
    #[error("host memory field `{field}` is missing from /proc/meminfo")]
    MissingField { field: &'static str },
    #[error("host memory file cannot be read")]
    MeminfoNotReadable(#[source] io::Error),
}
