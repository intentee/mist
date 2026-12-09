pub struct NamedTrial<TRun> {
    pub trial_name: &'static str,
    pub run: TRun,
}
