use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStatus {
    pub code: u32,
}

impl CudaStatus {
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.code == 0
    }

    /// # Errors
    ///
    /// Returns the error that `failure` makes of the status of a driver call that did not succeed.
    pub fn result_of<TError>(
        code: c_uint,
        failure: impl FnOnce(Self) -> TError,
    ) -> Result<(), TError> {
        let status = Self { code };

        if status.is_success() {
            Ok(())
        } else {
            Err(failure(status))
        }
    }
}
