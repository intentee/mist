/// Bytes per KiB as reported by Linux `/proc/meminfo` (`kB` entries in `fs/proc/meminfo.c`).
pub const KIBIBYTE_BYTES: u64 = 1_024;
/// Linux procfs path reporting host memory counters.
pub const PROC_MEMINFO_PATH: &str = "/proc/meminfo";
