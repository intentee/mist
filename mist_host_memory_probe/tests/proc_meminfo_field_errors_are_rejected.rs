use mist_host_memory_probe::host_memory_info::HostMemoryInfo;
use mist_host_memory_probe::host_memory_probe_error::HostMemoryProbeError;

#[test]
fn proc_meminfo_field_errors_are_rejected() {
    assert!(matches!(
        HostMemoryInfo::parse_proc_meminfo("MemTotal: 1024 kB\n"),
        Err(HostMemoryProbeError::MissingField {
            field: "MemAvailable"
        })
    ));
    assert!(matches!(
        HostMemoryInfo::parse_proc_meminfo("MemTotal: 1024 MB\nMemAvailable: 512 kB\n"),
        Err(HostMemoryProbeError::InvalidFieldValue { field: "MemTotal" })
    ));
    assert!(matches!(
        HostMemoryInfo::parse_proc_meminfo("MemTotal: abc kB\nMemAvailable: 512 kB\n"),
        Err(HostMemoryProbeError::InvalidFieldInteger {
            field: "MemTotal",
            ..
        })
    ));
    assert!(matches!(
        HostMemoryInfo::parse_proc_meminfo(
            "MemTotal: 18446744073709551615 kB\nMemAvailable: 512 kB\n"
        ),
        Err(HostMemoryProbeError::ByteCountOverflow { field: "MemTotal" })
    ));
}
