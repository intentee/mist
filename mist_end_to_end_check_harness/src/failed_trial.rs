#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FailedTrial {
    pub served_model_id: &'static str,
    pub trial_name: &'static str,
}
