#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelAndEmulatedOutputs {
    pub kernel_output_bytes: Vec<u8>,
    pub emulated_output_bytes: Vec<u8>,
}
