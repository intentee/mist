use std::error::Error;
use std::iter;

#[must_use]
pub fn error_chain_message(error: &(dyn Error + 'static)) -> String {
    iter::successors(Some(error), |&cause| cause.source())
        .map(ToString::to_string)
        .collect::<Vec<String>>()
        .join(": ")
}
