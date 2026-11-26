use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::convolution_states::ConvolutionStates;
use crate::state_slot_sequences::StateSlotSequences;

#[derive(Clone, Copy, Debug)]
pub struct CausalConvolveChannels<'allocations> {
    pub inputs: &'allocations CudaDeviceRegion,
    pub channel_kernels: &'allocations CudaDeviceRegion,
    pub token_count: NonZeroU32,
    pub sequences: StateSlotSequences<'allocations>,
    pub states: ConvolutionStates<'allocations>,
    pub outputs: &'allocations CudaDeviceRegion,
}
