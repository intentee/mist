use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;
use std::net::SocketAddr;

use crate::mist_command_announcement_error::MistCommandAnnouncementError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MistCommandAnnouncement<'model> {
    Loads {
        served_model_id: &'model str,
    },
    Quantizes {
        served_model_id: &'model str,
    },
    Serves {
        served_model_id: &'model str,
        address: SocketAddr,
    },
}

impl MistCommandAnnouncement<'_> {
    /// # Errors
    ///
    /// Returns the [`MistCommandAnnouncementError`] of a line that does not announce the model as served, or whose announced address is not a socket address.
    pub fn served_address(
        announcement: &str,
        served_model_id: &str,
    ) -> Result<SocketAddr, MistCommandAnnouncementError> {
        announcement
            .strip_prefix(&Self::serving_prefix(served_model_id))
            .ok_or_else(|| MistCommandAnnouncementError::ModelNotAnnouncedAsServed {
                served_model_id: served_model_id.to_owned(),
                announcement: announcement.to_owned(),
            })
            .and_then(|announced_address| {
                announced_address.parse().map_err(|source| {
                    MistCommandAnnouncementError::ServedAddressNotParsed {
                        announced_address: announced_address.to_owned(),
                        source,
                    }
                })
            })
    }

    fn serving_prefix(served_model_id: &str) -> String {
        format!("mist serves {served_model_id} at ")
    }
}

impl Display for MistCommandAnnouncement<'_> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loads { served_model_id } => write!(formatter, "mist loads {served_model_id}"),
            Self::Quantizes { served_model_id } => {
                write!(formatter, "mist quantizes {served_model_id}")
            }
            Self::Serves {
                served_model_id,
                address,
            } => write!(
                formatter,
                "{}{address}",
                Self::serving_prefix(served_model_id)
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;
    use std::net::SocketAddr;

    use super::MistCommandAnnouncement;
    use crate::mist_command_announcement_error::MistCommandAnnouncementError;

    #[test]
    fn served_address_is_read_back_from_the_serving_announcement() {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, 8080));

        assert_eq!(
            MistCommandAnnouncement::served_address(
                &MistCommandAnnouncement::Serves {
                    served_model_id: "qwen3.5-0.8b",
                    address,
                }
                .to_string(),
                "qwen3.5-0.8b"
            )
            .unwrap(),
            address
        );
    }

    #[test]
    fn loading_announcement_does_not_announce_the_model_as_served() {
        assert!(matches!(
            MistCommandAnnouncement::served_address(
                &MistCommandAnnouncement::Loads {
                    served_model_id: "qwen3.5-0.8b"
                }
                .to_string(),
                "qwen3.5-0.8b"
            ),
            Err(MistCommandAnnouncementError::ModelNotAnnouncedAsServed { .. })
        ));
    }

    #[test]
    fn serving_announcement_whose_address_is_not_a_socket_address_is_rejected() {
        assert!(matches!(
            MistCommandAnnouncement::served_address("mist serves qwen3.5-0.8b at nowhere", "qwen3.5-0.8b"),
            Err(MistCommandAnnouncementError::ServedAddressNotParsed { announced_address, .. })
                if announced_address == "nowhere"
        ));
    }
}
