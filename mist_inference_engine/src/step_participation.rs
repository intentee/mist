pub enum StepParticipation<TScheduled> {
    Idle,
    Scheduled(TScheduled),
}
