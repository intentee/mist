use std::collections::BTreeMap;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_executable_graph::CudaExecutableGraph;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::capture_executable_graph::capture_executable_graph;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

const PIECEWISE_MIXED_GRAPH_BUCKETS: [u32; 12] =
    [4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PiecewiseMixedGraphKey {
    bucket_tokens: NonZeroU32,
    defer_history_commit: bool,
}

/// Bucketed cache of piecewise CUDA graphs for mixed and prefill rounds keyed by padded token count and verify mode.
#[derive(Debug)]
pub struct PiecewiseMixedGraphCache {
    graphs: BTreeMap<PiecewiseMixedGraphKey, Vec<CudaExecutableGraph>>,
    max_token_count: NonZeroU32,
}

impl PiecewiseMixedGraphCache {
    #[must_use]
    pub const fn with_max_token_count(max_token_count: NonZeroU32) -> Self {
        Self {
            graphs: BTreeMap::new(),
            max_token_count,
        }
    }

    #[must_use]
    pub fn bucket_for_token_count(&self, token_count: NonZeroU32) -> NonZeroU32 {
        let max_tokens = self.max_token_count.get();
        let requested = token_count.get().min(max_tokens);
        let bucket = PIECEWISE_MIXED_GRAPH_BUCKETS
            .iter()
            .copied()
            .find(|&candidate| candidate >= requested)
            .map_or(max_tokens, |candidate| candidate.min(max_tokens));
        NonZeroU32::new(bucket).unwrap_or(self.max_token_count)
    }

    /// Destroys every cached executable graph on `device`, returning the first driver error.
    pub fn destroy(self, device: &CudaDevice) -> Result<(), Qwen4CudaBackendError> {
        let mut status = Ok(());
        for (_, segments) in self.graphs {
            for graph in segments {
                let res = graph
                    .destroy(device)
                    .map_err(Qwen4CudaBackendError::CudaDriver);
                status = status.and(res);
            }
        }
        status
    }

    /// Replays cached piecewise token-only graph segments for `bucket_tokens` interleaved with eager stateful work,
    /// or captures and caches every segment on first use.
    pub fn execute_or_capture(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        bucket_tokens: NonZeroU32,
        defer_history_commit: bool,
        segment_count: usize,
        mut run_with_piece: impl FnMut(
            &mut dyn FnMut(
                usize,
                &mut dyn FnMut() -> Result<(), Qwen4CudaBackendError>,
            ) -> Result<(), Qwen4CudaBackendError>,
        ) -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError> {
        let key = PiecewiseMixedGraphKey {
            bucket_tokens,
            defer_history_commit,
        };
        if let Some(segments) = self.graphs.get(&key) {
            return run_with_piece(&mut |segment_index, _| {
                segments
                    .get(segment_index)
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|graph| {
                        stream
                            .launch_graph(device, graph)
                            .map_err(Qwen4CudaBackendError::CudaDriver)
                    })
            });
        }

        let mut captured = Vec::with_capacity(segment_count);
        let outcome = run_with_piece(&mut |_, enqueue_piece| {
            capture_executable_graph(device, stream, enqueue_piece).and_then(|graph| {
                let launch = stream
                    .launch_graph(device, &graph)
                    .map_err(Qwen4CudaBackendError::CudaDriver);
                captured.push(graph);
                launch
            })
        });

        match outcome {
            Ok(()) => {
                self.graphs.insert(key, captured);
                Ok(())
            }
            Err(error) => {
                for graph in captured {
                    let _: Result<(), CudaDriverError> = graph.destroy(device);
                }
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

    use super::PiecewiseMixedGraphCache;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn piecewise_mixed_graph_cache_buckets_captures_replays_and_cleans_up_on_failure() {
        let device = CudaDevice::open_only_visible().unwrap();
        let stream = CudaStream::new(&device).unwrap();
        let allocation = device.allocate_memory(64).unwrap();
        let mut cache =
            PiecewiseMixedGraphCache::with_max_token_count(NonZeroU32::new(100).unwrap());

        assert_eq!(
            cache.bucket_for_token_count(NonZeroU32::new(5).unwrap()),
            NonZeroU32::new(8).unwrap()
        );
        assert_eq!(
            cache.bucket_for_token_count(NonZeroU32::new(97).unwrap()),
            NonZeroU32::new(100).unwrap()
        );

        let bucket_eight = NonZeroU32::new(8).unwrap();
        let mut eager_calls = 0_u32;
        cache
            .execute_or_capture(&device, &stream, bucket_eight, false, 2, |piece| {
                piece(0, &mut || {
                    stream
                        .zero_memory_async(&device, &allocation.region)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })?;
                eager_calls = eager_calls.saturating_add(1);
                piece(1, &mut || {
                    stream
                        .zero_memory_async(&device, &allocation.region)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
            })
            .unwrap();

        cache
            .execute_or_capture(&device, &stream, bucket_eight, false, 2, |piece| {
                piece(0, &mut || Err(Qwen4CudaBackendError::ByteSizeOverflow))?;
                eager_calls = eager_calls.saturating_add(1);
                piece(1, &mut || Err(Qwen4CudaBackendError::ByteSizeOverflow))
            })
            .unwrap();
        assert_eq!(eager_calls, 2);

        let bucket_sixteen = NonZeroU32::new(16).unwrap();
        let partial_failure =
            cache.execute_or_capture(&device, &stream, bucket_sixteen, false, 2, |piece| {
                piece(0, &mut || {
                    stream
                        .zero_memory_async(&device, &allocation.region)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })?;
                piece(1, &mut || Err(Qwen4CudaBackendError::ByteSizeOverflow))
            });
        assert!(matches!(
            partial_failure,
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
