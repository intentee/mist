/// How a [`ResolvedDeviceProfile`](crate::resolved_device_profile::ResolvedDeviceProfile) was obtained at startup.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceProfileOrigin {
    /// Matched a calibrated static device profile.
    VerifiedStaticProfile,
    /// Derived dynamically from probed device and host hardware limits.
    ProbedHardwareProfile,
}
