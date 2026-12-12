use std::collections::VecDeque;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_executable_graph::CudaExecutableGraph;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

/// Bounded cache of instantiated decode CUDA graphs keyed by 1-based decode batch size.
#[derive(Debug)]
pub struct DecodeGraphCache {
    graphs: Vec<Option<CudaExecutableGraph>>,
    cached_indices: VecDeque<usize>,
    max_cached_graphs: usize,
}

impl DecodeGraphCache {
    /// Preallocates entries for batch sizes `1..=max_batch_size` with a resident cap of `max_cached_graphs`.
    pub fn with_max_batch_and_cached_graphs(
        max_batch_size: usize,
        max_cached_graphs: usize,
    ) -> Self {
        Self {
            graphs: (0..max_batch_size).map(|_| None).collect(),
            cached_indices: VecDeque::with_capacity(max_cached_graphs),
            max_cached_graphs,
        }
    }

    /// Destroys every cached executable graph on `device`, returning the first driver error.
    pub fn destroy(self, device: &CudaDevice) -> Result<(), Qwen4CudaBackendError> {
        let mut status = Ok(());
        for executable_graph in self.graphs.into_iter().flatten() {
            let next = executable_graph
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver);
            status = status.and(next);
        }
        status
    }

    /// Launches the cached graph for `batch_size`, or captures, instantiates, caches, and launches it on first use.
    /// Batch sizes above `max_batch_size` execute `enqueue_work` eagerly without capture.
    pub fn launch_cached_or_capture(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        batch_size: NonZeroU32,
        enqueue_work: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError> {
        let index = (batch_size.get() as usize).saturating_sub(1);
        match self.graphs.get(index) {
            None => enqueue_work(),
            Some(Some(executable_graph)) => stream
                .launch_graph(device, executable_graph)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            Some(None) => self
                .evict_oldest_if_full(device, stream)
                .and_then(|()| {
                    stream
                        .begin_capture(device)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
                .and_then(|()| match enqueue_work() {
                    Ok(()) => stream
                        .end_capture(device)
                        .map_err(Qwen4CudaBackendError::CudaDriver),
                    Err(error) => {
                        let _: Result<(), CudaDriverError> = stream
                            .end_capture(device)
                            .and_then(|aborted| aborted.destroy(device));
                        Err(error)
                    }
                })
                .and_then(|captured| {
                    captured
                        .instantiate(device)
                        .and_then(|executable_graph| {
                            captured.destroy(device).map(|()| executable_graph)
                        })
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
                .and_then(|executable_graph| {
                    let launch = stream
                        .launch_graph(device, &executable_graph)
                        .map_err(Qwen4CudaBackendError::CudaDriver);
                    let _: Option<()> = self.graphs.get_mut(index).map(|entry| {
                        *entry = Some(executable_graph);
                        self.cached_indices.push_back(index);
                    });
                    launch
                }),
        }
    }

    fn evict_oldest_if_full(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
    ) -> Result<(), Qwen4CudaBackendError> {
        if self.cached_indices.len() >= self.max_cached_graphs
            && let Some(evicted_index) = self.cached_indices.pop_front()
            && let Some(evicted_graph) = self.graphs.get_mut(evicted_index).and_then(Option::take)
        {
            stream
                .synchronize(device)
                .and_then(|()| evicted_graph.destroy(device))
                .map_err(Qwen4CudaBackendError::CudaDriver)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_cuda_driver_api::cuda_device::CudaDevice;
    use mist_cuda_driver_api::cuda_stream::CudaStream;

    use super::DecodeGraphCache;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn decode_graph_cache_captures_replays_evicts_handles_failure_and_releases_cleanly() {
        let device = CudaDevice::open_only_visible().unwrap();
        let stream = CudaStream::new(&device).unwrap();
        let allocation = device.allocate_memory(64).unwrap();
        let mut cache = DecodeGraphCache::with_max_batch_and_cached_graphs(3, 1);

        cache
            .launch_cached_or_capture(&device, &stream, NonZeroU32::new(1).unwrap(), || {
                stream
                    .zero_memory_async(&device, &allocation.region)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .unwrap();
        cache
            .launch_cached_or_capture(&device, &stream, NonZeroU32::new(1).unwrap(), || {
                Err(Qwen4CudaBackendError::ByteSizeOverflow)
            })
            .unwrap();
        cache
            .launch_cached_or_capture(&device, &stream, NonZeroU32::new(3).unwrap(), || {
                stream
                    .zero_memory_async(&device, &allocation.region)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .unwrap();

        let failed =
            cache.launch_cached_or_capture(&device, &stream, NonZeroU32::new(2).unwrap(), || {
                Err(Qwen4CudaBackendError::ByteSizeOverflow)
            });
        assert!(matches!(
            failed,
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        let mut eager_ran = false;
        cache
            .launch_cached_or_capture(&device, &stream, NonZeroU32::new(99).unwrap(), || {
                eager_ran = true;
                Ok(())
            })
            .unwrap();
        assert!(eager_ran);

        stream.synchronize(&device).unwrap();
        cache.destroy(&device).unwrap();
        device.free_memory(allocation).unwrap();
        stream.destroy(&device).unwrap();
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }
}
