/// Workload class inspected by admission control for work-conserving mixed-load slot caps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionWorkloadClass {
    Completion,
    Decision,
}
