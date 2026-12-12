use mist_dtype::dtype::Dtype;

/// Targeted modification applied to one tensor when building a synthetic Qwen4 test checkpoint.
#[derive(Clone)]
pub enum SyntheticTensorMutation {
    FillBf16Nan {
        name: &'static str,
    },
    Remove {
        name: &'static str,
    },
    Replace {
        name: &'static str,
        shape: Vec<u64>,
        dtype: &'static dyn Dtype,
        bytes: Vec<u8>,
    },
    TruncateTensorAfterValidation {
        name: &'static str,
    },
}
