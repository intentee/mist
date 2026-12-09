use std::net::AddrParseError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MistCommandAnnouncementError {
    #[error("{announcement:?} does not announce that {served_model_id} is served")]
    ModelNotAnnouncedAsServed {
        served_model_id: String,
        announcement: String,
    },
    #[error("the announced address {announced_address:?} is not a socket address")]
    ServedAddressNotParsed {
        announced_address: String,
        #[source]
        source: AddrParseError,
    },
}
