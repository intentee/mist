#![cfg(test)]

mod fetching_from_an_unreachable_hub_exits_with_failure;
#[cfg(feature = "cuda")]
mod serving_an_uncached_model_exits_with_failure;
#[cfg(feature = "cuda")]
mod serving_an_unsupported_model_exits_with_failure;
