use mist_host_memory_probe::host_memory_info::HostMemoryInfo;
use mist_host_memory_probe::host_memory_probe_error::HostMemoryProbeError;

#[test]
fn available_memory_below_budget_is_rejected() {
    let memory =
        HostMemoryInfo::parse_proc_meminfo("MemTotal:       32768 kB\nMemAvailable:   16384 kB\n")
            .unwrap();

    assert_eq!(memory.total_bytes, 33_554_432);
    assert_eq!(memory.available_bytes, 16_777_216);
    assert!(matches!(
        memory.ensure_available(16_777_217),
        Err(HostMemoryProbeError::AvailableMemoryBelowBudget {
            available_bytes: 16_777_216,
            required_bytes: 16_777_217,
        })
    ));
}
