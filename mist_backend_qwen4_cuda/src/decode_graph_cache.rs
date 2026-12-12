use std::collections::BTreeMap;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_executable_graph::CudaExecutableGraph;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::decode_graph_key::DecodeGraphKey;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

const DECODE_GRAPH_BUCKETS: [u32; 16] =
    [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128];

fn capture_executable_graph(
    device: &CudaDevice,
    stream: &CudaStream,
    enqueue_work: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
) -> Result<CudaExecutableGraph, Qwen4CudaBackendError> {
    stream
        .begin_capture(device)
        .map_err(Qwen4CudaBackendError::CudaDriver)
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
                .and_then(|executable| captured.destroy(device).map(|()| executable))
                .map_err(Qwen4CudaBackendError::CudaDriver)
        })
}

#[derive(Debug)]
struct PrePostPleGraph {
    pre_ple: CudaExecutableGraph,
    post_ple: CudaExecutableGraph,
}

/// Bucketed cache of pre-PLE and post-PLE decode CUDA graph pairs keyed by `(readout_kind, bucket_size)`.
#[derive(Debug)]
pub struct DecodeGraphCache {
    graphs: BTreeMap<DecodeGraphKey, PrePostPleGraph>,
    max_batch_size: u32,
}

impl DecodeGraphCache {
    #[must_use]
    pub const fn with_max_batch_size(max_batch_size: u32) -> Self {
        Self {
            graphs: BTreeMap::new(),
            max_batch_size,
        }
    }

    #[must_use]
    pub fn bucket_for_batch_size(&self, batch_size: NonZeroU32) -> Option<NonZeroU32> {
        let requested = batch_size.get();
        if requested > self.max_batch_size {
            return None;
        }
        let bucket = DECODE_GRAPH_BUCKETS
            .iter()
            .copied()
            .find(|&candidate| candidate >= requested)
            .map_or(self.max_batch_size, |candidate| {
                candidate.min(self.max_batch_size)
            });
        NonZeroU32::new(bucket)
    }

    /// Destroys every cached pre/post-PLE executable graph on `device`, returning the first driver error.
    pub fn destroy(self, device: &CudaDevice) -> Result<(), Qwen4CudaBackendError> {
        let mut status = Ok(());
        for (_, PrePostPleGraph { pre_ple, post_ple }) in self.graphs {
            let pre_res = pre_ple
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver);
            let post_res = post_ple
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver);
            status = status.and(pre_res).and(post_res);
        }
        status
    }

    /// Launches the cached pre/post-PLE graph pair for `key` with
    /// `between_pre_and_post` executed outside capture between them, or captures and caches on first use.
    pub fn launch_pre_post_ple_or_capture(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        key: DecodeGraphKey,
        enqueue_pre_ple: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
        between_pre_and_post: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
        enqueue_post_ple: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError> {
        if let Some(PrePostPleGraph { pre_ple, post_ple }) = self.graphs.get(&key) {
            return stream
                .launch_graph(device, pre_ple)
                .map_err(Qwen4CudaBackendError::CudaDriver)
                .and_then(|()| between_pre_and_post())
                .and_then(|()| {
                    stream
                        .launch_graph(device, post_ple)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                });
        }

        let pre_ple = capture_executable_graph(device, stream, enqueue_pre_ple)?;
        let post_result = stream
            .launch_graph(device, &pre_ple)
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| between_pre_and_post())
            .and_then(|()| capture_executable_graph(device, stream, enqueue_post_ple));

        match post_result {
            Ok(post_ple) => {
                let launch = stream
                    .launch_graph(device, &post_ple)
                    .map_err(Qwen4CudaBackendError::CudaDriver);
                self.graphs
                    .insert(key, PrePostPleGraph { pre_ple, post_ple });
                launch
            }
            Err(error) => {
                let _: Result<(), CudaDriverError> = pre_ple.destroy(device);
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_cuda_driver_api::cuda_device::CudaDevice;
    use mist_cuda_driver_api::cuda_stream::CudaStream;

    use super::DecodeGraphCache;
    use crate::decode_graph_key::DecodeGraphKey;
    use crate::decode_graph_readout_kind::DecodeGraphReadoutKind;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn decode_graph_cache_buckets_captures_replays_and_cleans_up_on_failure() {
        let device = CudaDevice::open_only_visible().unwrap();
        let stream = CudaStream::new(&device).unwrap();
        let allocation = device.allocate_memory(64).unwrap();
        let mut cache = DecodeGraphCache::with_max_batch_size(65);

        assert_eq!(
            cache.bucket_for_batch_size(NonZeroU32::new(5).unwrap()),
            NonZeroU32::new(8)
        );
        assert_eq!(
            cache.bucket_for_batch_size(NonZeroU32::new(65).unwrap()),
            NonZeroU32::new(65)
        );
        assert_eq!(
            cache.bucket_for_batch_size(NonZeroU32::new(99).unwrap()),
            None
        );

        let mut between_calls = 0_u32;
        let highest_one = DecodeGraphKey {
            readout_kind: DecodeGraphReadoutKind::HighestLogit,
            bucket_size: NonZeroU32::new(1).unwrap(),
        };
        let sampled_two = DecodeGraphKey {
            readout_kind: DecodeGraphReadoutKind::GpuSampled,
            bucket_size: NonZeroU32::new(2).unwrap(),
        };
        cache
            .launch_pre_post_ple_or_capture(
                &device,
                &stream,
                highest_one,
                || {
                    stream
                        .zero_memory_async(&device, &allocation.region)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                },
                || {
                    between_calls = between_calls.saturating_add(1);
                    Ok(())
                },
                || {
                    stream
                        .zero_memory_async(&device, &allocation.region)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                },
            )
            .unwrap();
        cache
            .launch_pre_post_ple_or_capture(
                &device,
                &stream,
                highest_one,
                || Err(Qwen4CudaBackendError::ByteSizeOverflow),
                || {
                    between_calls = between_calls.saturating_add(1);
                    Ok(())
                },
                || Err(Qwen4CudaBackendError::ByteSizeOverflow),
            )
            .unwrap();
        assert_eq!(between_calls, 2);

        let pre_failed = cache.launch_pre_post_ple_or_capture(
            &device,
            &stream,
            sampled_two,
            || Err(Qwen4CudaBackendError::ByteSizeOverflow),
            || Ok(()),
            || Ok(()),
        );
        assert!(matches!(
            pre_failed,
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        let post_failed = cache.launch_pre_post_ple_or_capture(
            &device,
            &stream,
            sampled_two,
            || {
                stream
                    .zero_memory_async(&device, &allocation.region)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            },
            || Ok(()),
            || Err(Qwen4CudaBackendError::ByteSizeOverflow),
        );
        assert!(matches!(
            post_failed,
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        stream.synchronize(&device).unwrap();
        cache.destroy(&device).unwrap();
        device.free_memory(allocation).unwrap();
        stream.destroy(&device).unwrap();
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }
}
