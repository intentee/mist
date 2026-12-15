/// Environment variable systemd sets to the datagram socket address for `Type=notify` units.
pub const NOTIFY_SOCKET_ENVIRONMENT_VARIABLE: &str = "NOTIFY_SOCKET";
/// Payload sent when initialization has completed and the service is ready.
pub const READY_PAYLOAD: &[u8] = b"READY=1\n";
/// Payload sent when a shutdown signal has been received and the service is stopping.
pub const STOPPING_PAYLOAD: &[u8] = b"STOPPING=1\n";
