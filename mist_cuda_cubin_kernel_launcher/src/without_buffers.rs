use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

pub trait WithoutBuffers {
    #[must_use]
    fn without_buffers(self) -> Self;
}

impl WithoutBuffers for CudaDeviceRegion {
    fn without_buffers(self) -> Self {
        Self {
            device_pointer: 0,
            byte_count: 0,
        }
    }
}

impl<TElement: WithoutBuffers, const ELEMENT_COUNT: usize> WithoutBuffers
    for [TElement; ELEMENT_COUNT]
{
    fn without_buffers(self) -> Self {
        self.map(WithoutBuffers::without_buffers)
    }
}
