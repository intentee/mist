#![cfg(test)]

mod fetching_from_an_unreachable_hub_exits_with_failure;
#[cfg(feature = "cuda")]
mod serving_a_decision_model_exits_with_failure;
#[cfg(feature = "cuda")]
mod serving_an_uncached_model_exits_with_failure;
#[cfg(feature = "cuda")]
mod serving_an_unsupported_model_exits_with_failure;
#[cfg(feature = "cuda")]
mod serving_qwen3_5_0_8b_reports_its_address_and_exits_cleanly_when_interrupted;
