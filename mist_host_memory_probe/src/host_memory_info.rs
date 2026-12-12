use std::fs;
use std::path::Path;

use crate::constants::KIBIBYTE_BYTES;
use crate::constants::PROC_MEMINFO_PATH;
use crate::host_memory_probe_error::HostMemoryProbeError;

const MEM_AVAILABLE_FIELD: &str = "MemAvailable";
const MEM_TOTAL_FIELD: &str = "MemTotal";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostMemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

impl HostMemoryInfo {
    /// Parses `MemTotal` and `MemAvailable` from Linux `/proc/meminfo` text.
    ///
    /// # Errors
    ///
    /// Returns [`HostMemoryProbeError`] when either required field is missing, malformed, or overflows `u64` bytes.
    pub fn parse_proc_meminfo(contents: &str) -> Result<Self, HostMemoryProbeError> {
        Self::parse_kibibyte_field(contents, MEM_TOTAL_FIELD).and_then(|total_bytes| {
            Self::parse_kibibyte_field(contents, MEM_AVAILABLE_FIELD).map(|available_bytes| Self {
                total_bytes,
                available_bytes,
            })
        })
    }

    /// Reads and parses a `/proc/meminfo`-formatted file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`HostMemoryProbeError`] when `path` cannot be read or parsed.
    pub fn read_from_path(path: &Path) -> Result<Self, HostMemoryProbeError> {
        fs::read_to_string(path)
            .map_err(HostMemoryProbeError::MeminfoNotReadable)
            .and_then(|contents| Self::parse_proc_meminfo(&contents))
    }

    /// Reads and parses `/proc/meminfo` from the host operating system.
    ///
    /// # Errors
    ///
    /// Returns [`HostMemoryProbeError`] when `/proc/meminfo` cannot be read or parsed.
    pub fn read_proc_meminfo() -> Result<Self, HostMemoryProbeError> {
        Self::read_from_path(Path::new(PROC_MEMINFO_PATH))
    }

    /// Verifies that the host has at least `required_bytes` of available RAM.
    ///
    /// # Errors
    ///
    /// Returns [`HostMemoryProbeError::AvailableMemoryBelowBudget`] when available memory is below `required_bytes`.
    pub const fn ensure_available(&self, required_bytes: u64) -> Result<(), HostMemoryProbeError> {
        if self.available_bytes < required_bytes {
            Err(HostMemoryProbeError::AvailableMemoryBelowBudget {
                available_bytes: self.available_bytes,
                required_bytes,
            })
        } else {
            Ok(())
        }
    }

    fn parse_kibibyte_field(
        contents: &str,
        field: &'static str,
    ) -> Result<u64, HostMemoryProbeError> {
        contents
            .lines()
            .find_map(|line| {
                line.split_once(':')
                    .filter(|&(key, _)| key == field)
                    .map(|(_, remainder)| remainder)
            })
            .ok_or(HostMemoryProbeError::MissingField { field })
            .and_then(|remainder| {
                let mut tokens = remainder.split_ascii_whitespace();
                let value_token = tokens.next();
                let unit_token = tokens.next();
                let extra_token = tokens.next();

                match (value_token, unit_token, extra_token) {
                    (Some(value_text), Some("kB"), None) => {
                        value_text.parse::<u64>().map_err(|source| {
                            HostMemoryProbeError::InvalidFieldInteger { field, source }
                        })
                    }
                    _ => Err(HostMemoryProbeError::InvalidFieldValue { field }),
                }
            })
            .and_then(|kibibytes| {
                kibibytes
                    .checked_mul(KIBIBYTE_BYTES)
                    .ok_or(HostMemoryProbeError::ByteCountOverflow { field })
            })
    }
}
