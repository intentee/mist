use mist_host_memory_probe::host_memory_info::HostMemoryInfo;

#[test]
fn host_proc_meminfo_reports_positive_total_and_available_memory() {
    let memory = HostMemoryInfo::read_proc_meminfo().unwrap();

    assert!(memory.total_bytes > 0);
    assert!(memory.available_bytes > 0);
    assert!(memory.ensure_available(memory.available_bytes).is_ok());
}
