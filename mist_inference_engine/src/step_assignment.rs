pub enum StepAssignment<TScheduled> {
    Idle,
    Scheduled(TScheduled),
}
