use std::env;
use std::ffi::OsString;
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::SocketAddr;
use std::os::unix::net::UnixDatagram;
use std::path::PathBuf;

use crate::constants::NOTIFY_SOCKET_ENVIRONMENT_VARIABLE;
use crate::constants::READY_PAYLOAD;
use crate::constants::STOPPING_PAYLOAD;
use crate::systemd_notify_error::SystemdNotifyError;

const READY_STATE: &str = "READY=1";
const STOPPING_STATE: &str = "STOPPING=1";

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SystemdNotifier {
    AbstractSocket(Vec<u8>),
    Inactive,
    PathSocket(PathBuf),
}

impl SystemdNotifier {
    /// Reads [`NOTIFY_SOCKET_ENVIRONMENT_VARIABLE`] from the process environment.
    #[must_use]
    pub fn from_environment() -> Self {
        Self::from_socket_value(env::var_os(NOTIFY_SOCKET_ENVIRONMENT_VARIABLE))
    }

    /// Parses a `NOTIFY_SOCKET` value into an active socket target or [`Self::Inactive`].
    #[must_use]
    pub fn from_socket_value(socket_value: Option<OsString>) -> Self {
        socket_value.map_or(Self::Inactive, |value| {
            let bytes = value.as_bytes();
            if bytes.is_empty() {
                Self::Inactive
            } else {
                bytes.strip_prefix(b"@").map_or_else(
                    || Self::PathSocket(PathBuf::from(&value)),
                    |abstract_name| {
                        if abstract_name.is_empty() {
                            Self::Inactive
                        } else {
                            Self::AbstractSocket(abstract_name.to_vec())
                        }
                    },
                )
            }
        })
    }

    /// Sends `READY=1` to systemd when active.
    ///
    /// # Errors
    ///
    /// Returns [`SystemdNotifyError`] when the configured notify socket address is invalid or the datagram cannot be delivered.
    pub fn notify_ready(&self) -> Result<(), SystemdNotifyError> {
        self.send(READY_STATE, READY_PAYLOAD)
    }

    /// Sends `STOPPING=1` to systemd when active.
    ///
    /// # Errors
    ///
    /// Returns [`SystemdNotifyError`] when the configured notify socket address is invalid or the datagram cannot be delivered.
    pub fn notify_stopping(&self) -> Result<(), SystemdNotifyError> {
        self.send(STOPPING_STATE, STOPPING_PAYLOAD)
    }

    fn send(&self, state: &'static str, payload: &[u8]) -> Result<(), SystemdNotifyError> {
        match self {
            Self::Inactive => Ok(()),
            Self::PathSocket(path) => UnixDatagram::unbound()
                .and_then(|socket| socket.send_to(payload, path))
                .map(drop)
                .map_err(|source| SystemdNotifyError::NotificationNotSent { state, source }),
            Self::AbstractSocket(name) => SocketAddr::from_abstract_name(name)
                .map_err(SystemdNotifyError::InvalidAbstractSocketName)
                .and_then(|address| {
                    UnixDatagram::unbound()
                        .and_then(|socket| socket.send_to_addr(payload, &address))
                        .map(drop)
                        .map_err(|source| SystemdNotifyError::NotificationNotSent { state, source })
                }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::SocketAddr;
    use std::os::unix::net::UnixDatagram;
    use std::process;

    use tempfile::TempDir;

    use super::SystemdNotifier;
    use crate::constants::READY_PAYLOAD;
    use crate::constants::STOPPING_PAYLOAD;
    use crate::systemd_notify_error::SystemdNotifyError;

    #[test]
    fn inactive_notifier_ignores_ready_and_stopping_notifications() {
        let notifier = SystemdNotifier::from_environment();
        assert_eq!(notifier, SystemdNotifier::Inactive);
        assert_eq!(
            SystemdNotifier::from_socket_value(None),
            SystemdNotifier::Inactive
        );
        assert_eq!(
            SystemdNotifier::from_socket_value(Some(OsString::new())),
            SystemdNotifier::Inactive
        );
        assert_eq!(
            SystemdNotifier::from_socket_value(Some(OsString::from("@"))),
            SystemdNotifier::Inactive
        );
        notifier.notify_ready().unwrap();
        notifier.notify_stopping().unwrap();
    }

    #[test]
    fn path_socket_notifier_delivers_ready_and_stopping_datagrams() {
        let directory = TempDir::new().unwrap();
        let socket_path = directory.path().join("notify.sock");
        let receiver = UnixDatagram::bind(&socket_path).unwrap();
        let notifier = SystemdNotifier::from_socket_value(Some(socket_path.into_os_string()));

        notifier.notify_ready().unwrap();
        let mut ready_buffer = [0_u8; 32];
        let ready_len = receiver.recv(&mut ready_buffer).unwrap();
        assert_eq!(ready_buffer.get(..ready_len), Some(READY_PAYLOAD));

        notifier.notify_stopping().unwrap();
        let mut stopping_buffer = [0_u8; 32];
        let stopping_len = receiver.recv(&mut stopping_buffer).unwrap();
        assert_eq!(stopping_buffer.get(..stopping_len), Some(STOPPING_PAYLOAD));
    }

    #[test]
    fn abstract_socket_notifier_delivers_ready_datagram() {
        let abstract_name = format!("mist-systemd-notify-test-{}", process::id());
        let address = SocketAddr::from_abstract_name(abstract_name.as_bytes()).unwrap();
        let receiver = UnixDatagram::bind_addr(&address).unwrap();
        let notifier =
            SystemdNotifier::from_socket_value(Some(OsString::from(format!("@{abstract_name}"))));

        notifier.notify_ready().unwrap();
        let mut buffer = [0_u8; 32];
        let len = receiver.recv(&mut buffer).unwrap();
        assert_eq!(buffer.get(..len), Some(READY_PAYLOAD));
    }

    #[test]
    fn missing_path_socket_and_invalid_abstract_socket_return_errors() {
        let directory = TempDir::new().unwrap();
        let missing_path = directory.path().join("absent.sock");
        let missing_notifier =
            SystemdNotifier::from_socket_value(Some(missing_path.into_os_string()));
        assert!(matches!(
            missing_notifier.notify_ready(),
            Err(SystemdNotifyError::NotificationNotSent {
                state: "READY=1",
                ..
            })
        ));

        let missing_abstract = SystemdNotifier::from_socket_value(Some(OsString::from(format!(
            "@mist-systemd-notify-absent-{}",
            process::id()
        ))));
        assert!(matches!(
            missing_abstract.notify_stopping(),
            Err(SystemdNotifyError::NotificationNotSent {
                state: "STOPPING=1",
                ..
            })
        ));

        let oversized_abstract = SystemdNotifier::from_socket_value(Some(OsString::from(format!(
            "@{}",
            "a".repeat(200)
        ))));
        assert!(matches!(
            oversized_abstract.notify_ready(),
            Err(SystemdNotifyError::InvalidAbstractSocketName(_))
        ));
    }
}
