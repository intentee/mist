use std::path::Path;

use mist_host_memory_probe::host_memory_info::HostMemoryInfo;
use mist_host_memory_probe::host_memory_probe_error::HostMemoryProbeError;

#[test]
fn missing_meminfo_file_is_rejected() {
    assert!(matches!(
        HostMemoryInfo::read_from_path(Path::new("/nonexistent/mist_host_memory_probe/meminfo")),
        Err(HostMemoryProbeError::MeminfoNotReadable(_))
    ));
}
