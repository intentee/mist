use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStatus {
    pub code: u32,
}

impl CudaStatus {
    /// # Errors
    ///
    /// Returns the error that `failure` makes of the status of a driver call that did not succeed.
    pub fn result_of<TError>(
        code: c_uint,
        failure: impl FnOnce(Self) -> TError,
    ) -> Result<(), TError> {
        if code == 0 {
            Ok(())
        } else {
            Err(failure(Self { code }))
        }
    }
}
