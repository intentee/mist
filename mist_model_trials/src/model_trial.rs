use crate::fixture_trial::FixtureTrial;

inventory::collect!(ModelTrial);

pub struct ModelTrial {
    pub trial_name: &'static str,
    pub served_model_id: fn() -> &'static str,
    pub fixture_trial: FixtureTrial,
}
