use crate::admission_workload_class::AdmissionWorkloadClass;

/// Request metadata inspected by admission control for prefix matching and slot isolation.
pub trait AdmissionRequest {
    fn prompt_token_ids(&self) -> &[u32];

    fn workload_class(&self) -> AdmissionWorkloadClass;
}
