use std::collections::BTreeMap;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_executable_graph::CudaExecutableGraph;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::capture_executable_graph::capture_executable_graph;
use crate::decode_graph_key::DecodeGraphKey;
use crate::mtp_chain_graph_key::MtpChainGraphKey;
use crate::mtp_chain_initial_graph_key::MtpChainInitialGraphKey;
use crate::mtp_draft_graph_key::MtpDraftGraphKey;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::verify_commit_graph_key::VerifyCommitGraphKey;

const DECODE_GRAPH_BUCKETS: [u32; 16] =
    [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128];
const MAX_VERIFY_COMMIT_GRAPHS: usize = 32;

#[derive(Debug)]
struct PrePostPleGraph {
    pre_ple: CudaExecutableGraph,
    post_ple: CudaExecutableGraph,
}

/// Bucketed cache of pre/post-PLE decode/verify CUDA graph pairs, MTP draft/initial/chain graphs,
/// and deferred speculative-verification commit graphs.
#[derive(Debug)]
pub struct DecodeGraphCache {
    graphs: BTreeMap<DecodeGraphKey, PrePostPleGraph>,
    mtp_draft_graphs: BTreeMap<MtpDraftGraphKey, CudaExecutableGraph>,
    mtp_chain_initial_graphs: BTreeMap<MtpChainInitialGraphKey, CudaExecutableGraph>,
    mtp_chain_graphs: BTreeMap<MtpChainGraphKey, CudaExecutableGraph>,
    verify_commit_graphs: BTreeMap<VerifyCommitGraphKey, CudaExecutableGraph>,
    max_batch_size: u32,
}

impl DecodeGraphCache {
    #[must_use]
    pub const fn with_max_batch_size(max_batch_size: u32) -> Self {
        Self {
            graphs: BTreeMap::new(),
            mtp_draft_graphs: BTreeMap::new(),
            mtp_chain_initial_graphs: BTreeMap::new(),
            mtp_chain_graphs: BTreeMap::new(),
            verify_commit_graphs: BTreeMap::new(),
            max_batch_size,
        }
    }

    #[must_use]
    pub fn bucket_for_batch_size(&self, batch_size: NonZeroU32) -> Option<NonZeroU32> {
        Self::bucket_within_limit(batch_size, self.max_batch_size)
    }

    #[must_use]
    pub fn bucket_within_limit(count: NonZeroU32, limit: u32) -> Option<NonZeroU32> {
        let requested = count.get();
        if requested > limit {
            return None;
        }
        let bucket = DECODE_GRAPH_BUCKETS
            .iter()
            .copied()
            .find(|&candidate| candidate >= requested)
            .map_or(limit, |candidate| candidate.min(limit));
        NonZeroU32::new(bucket)
    }

    /// Destroys every cached executable graph on `device`, returning the first driver error.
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
        for (_, graph) in self.mtp_draft_graphs {
            let graph_res = graph
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver);
            status = status.and(graph_res);
        }
        for (_, graph) in self.mtp_chain_initial_graphs {
            let graph_res = graph
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver);
            status = status.and(graph_res);
        }
        for (_, graph) in self.mtp_chain_graphs {
            let graph_res = graph
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver);
            status = status.and(graph_res);
        }
        for (_, graph) in self.verify_commit_graphs {
            let graph_res = graph
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver);
            status = status.and(graph_res);
        }
        status
    }

    /// Launches the cached MTP chain initial-step graph for `key`, or captures and caches it on first use.
    pub fn launch_mtp_chain_initial_or_capture(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        key: MtpChainInitialGraphKey,
        enqueue_initial: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError> {
        if let Some(graph) = self.mtp_chain_initial_graphs.get(&key) {
            return stream
                .launch_graph(device, graph)
                .map_err(Qwen4CudaBackendError::CudaDriver);
        }

        let graph = capture_executable_graph(device, stream, enqueue_initial)?;
        let launch = stream
            .launch_graph(device, &graph)
            .map_err(Qwen4CudaBackendError::CudaDriver);
        self.mtp_chain_initial_graphs.insert(key, graph);
        launch
    }

    /// Launches the cached multi-step MTP chain graph for `key`, or captures and caches it on first use.
    pub fn launch_mtp_chain_or_capture(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        key: MtpChainGraphKey,
        enqueue_chain: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError> {
        if let Some(graph) = self.mtp_chain_graphs.get(&key) {
            return stream
                .launch_graph(device, graph)
                .map_err(Qwen4CudaBackendError::CudaDriver);
        }

        let graph = capture_executable_graph(device, stream, enqueue_chain)?;
        let launch = stream
            .launch_graph(device, &graph)
            .map_err(Qwen4CudaBackendError::CudaDriver);
        self.mtp_chain_graphs.insert(key, graph);
        launch
    }

    /// Launches the cached single-token MTP draft graph for `key`, or captures and caches it on first use.
    pub fn launch_mtp_draft_or_capture(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        key: MtpDraftGraphKey,
        enqueue_mtp: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError> {
        if let Some(graph) = self.mtp_draft_graphs.get(&key) {
            return stream
                .launch_graph(device, graph)
                .map_err(Qwen4CudaBackendError::CudaDriver);
        }

        let graph = capture_executable_graph(device, stream, enqueue_mtp)?;
        let launch = stream
            .launch_graph(device, &graph)
            .map_err(Qwen4CudaBackendError::CudaDriver);
        self.mtp_draft_graphs.insert(key, graph);
        launch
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

    /// Launches the cached deferred verification commit graph for `key`, or captures and caches it
    /// up to `MAX_VERIFY_COMMIT_GRAPHS`, falling back to eager launch once the cache is full.
    pub fn launch_verify_commit_or_capture(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        key: VerifyCommitGraphKey,
        enqueue_commit: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError> {
        if let Some(graph) = self.verify_commit_graphs.get(&key) {
            return stream
                .launch_graph(device, graph)
                .map_err(Qwen4CudaBackendError::CudaDriver);
        }
        if self.verify_commit_graphs.len() >= MAX_VERIFY_COMMIT_GRAPHS {
            return enqueue_commit();
        }

        let graph = capture_executable_graph(device, stream, enqueue_commit)?;
        let launch = stream
            .launch_graph(device, &graph)
            .map_err(Qwen4CudaBackendError::CudaDriver);
        self.verify_commit_graphs.insert(key, graph);
        launch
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
    use crate::mtp_chain_graph_key::MtpChainGraphKey;
    use crate::mtp_chain_initial_graph_key::MtpChainInitialGraphKey;
    use crate::mtp_draft_graph_key::MtpDraftGraphKey;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
    use crate::verify_commit_graph_key::VerifyCommitGraphKey;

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
            sequence_bucket_size: NonZeroU32::new(1).unwrap(),
            tokens_per_sequence: NonZeroU32::MIN,
            defer_history_commit: false,
        };
        let sampled_two = DecodeGraphKey {
            readout_kind: DecodeGraphReadoutKind::GpuSampled,
            sequence_bucket_size: NonZeroU32::new(2).unwrap(),
            tokens_per_sequence: NonZeroU32::MIN,
            defer_history_commit: false,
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

    #[test]
    fn mtp_draft_and_chain_graph_cache_captures_replays_and_propagates_errors() {
        let device = CudaDevice::open_only_visible().unwrap();
        let stream = CudaStream::new(&device).unwrap();
        let allocation = device.allocate_memory(64).unwrap();
        let mut cache = DecodeGraphCache::with_max_batch_size(65);
        let mtp_key = MtpDraftGraphKey {
            bucket_size: NonZeroU32::new(4).unwrap(),
        };
        cache
            .launch_mtp_draft_or_capture(&device, &stream, mtp_key, || {
                stream
                    .zero_memory_async(&device, &allocation.region)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .unwrap();
        cache
            .launch_mtp_draft_or_capture(&device, &stream, mtp_key, || {
                Err(Qwen4CudaBackendError::ByteSizeOverflow)
            })
            .unwrap();
        let mtp_failed = cache.launch_mtp_draft_or_capture(
            &device,
            &stream,
            MtpDraftGraphKey {
                bucket_size: NonZeroU32::new(2).unwrap(),
            },
            || Err(Qwen4CudaBackendError::ByteSizeOverflow),
        );
        assert!(matches!(
            mtp_failed,
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        let chain_key = MtpChainGraphKey {
            bucket_size: NonZeroU32::new(4).unwrap(),
            chain_depth: NonZeroU32::new(3).unwrap(),
        };
        cache
            .launch_mtp_chain_or_capture(&device, &stream, chain_key, || {
                stream
                    .zero_memory_async(&device, &allocation.region)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .unwrap();
        cache
            .launch_mtp_chain_or_capture(&device, &stream, chain_key, || {
                Err(Qwen4CudaBackendError::ByteSizeOverflow)
            })
            .unwrap();
        let chain_failed = cache.launch_mtp_chain_or_capture(
            &device,
            &stream,
            MtpChainGraphKey {
                bucket_size: NonZeroU32::new(2).unwrap(),
                chain_depth: NonZeroU32::new(2).unwrap(),
            },
            || Err(Qwen4CudaBackendError::ByteSizeOverflow),
        );
        assert!(matches!(
            chain_failed,
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        stream.synchronize(&device).unwrap();
        cache.destroy(&device).unwrap();
        device.free_memory(allocation).unwrap();
        stream.destroy(&device).unwrap();
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }

    #[test]
    fn mtp_chain_initial_and_verify_commit_graph_cache_captures_replays_and_propagates_errors() {
        let device = CudaDevice::open_only_visible().unwrap();
        let stream = CudaStream::new(&device).unwrap();
        let allocation = device.allocate_memory(64).unwrap();
        let mut cache = DecodeGraphCache::with_max_batch_size(65);

        let initial_key = MtpChainInitialGraphKey {
            sequence_bucket_size: NonZeroU32::new(4).unwrap(),
            token_bucket_size: NonZeroU32::new(8).unwrap(),
        };
        cache
            .launch_mtp_chain_initial_or_capture(&device, &stream, initial_key, || {
                stream
                    .zero_memory_async(&device, &allocation.region)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .unwrap();
        cache
            .launch_mtp_chain_initial_or_capture(&device, &stream, initial_key, || {
                Err(Qwen4CudaBackendError::ByteSizeOverflow)
            })
            .unwrap();
        assert!(matches!(
            cache.launch_mtp_chain_initial_or_capture(
                &device,
                &stream,
                MtpChainInitialGraphKey {
                    sequence_bucket_size: NonZeroU32::new(2).unwrap(),
                    token_bucket_size: NonZeroU32::new(4).unwrap(),
                },
                || Err(Qwen4CudaBackendError::ByteSizeOverflow),
            ),
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        let commit_key = VerifyCommitGraphKey {
            sequence_count: NonZeroU32::new(4).unwrap(),
            token_count: NonZeroU32::new(16).unwrap(),
            gdn_chunk_crossings: 2,
            gdn_crossing_pass1_sequences: 1,
        };
        cache
            .launch_verify_commit_or_capture(&device, &stream, commit_key, || {
                stream
                    .zero_memory_async(&device, &allocation.region)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .unwrap();
        cache
            .launch_verify_commit_or_capture(&device, &stream, commit_key, || {
                Err(Qwen4CudaBackendError::ByteSizeOverflow)
            })
            .unwrap();
        assert!(matches!(
            cache.launch_verify_commit_or_capture(
                &device,
                &stream,
                VerifyCommitGraphKey {
                    sequence_count: NonZeroU32::new(2).unwrap(),
                    token_count: NonZeroU32::new(8).unwrap(),
                    gdn_chunk_crossings: 0,
                    gdn_crossing_pass1_sequences: 0,
                },
                || Err(Qwen4CudaBackendError::ByteSizeOverflow),
            ),
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        for idx in 1_u32..=34 {
            cache
                .launch_verify_commit_or_capture(
                    &device,
                    &stream,
                    VerifyCommitGraphKey {
                        sequence_count: NonZeroU32::new(4).unwrap(),
                        token_count: NonZeroU32::new(16).unwrap(),
                        gdn_chunk_crossings: idx.saturating_add(10),
                        gdn_crossing_pass1_sequences: 0,
                    },
                    || {
                        stream
                            .zero_memory_async(&device, &allocation.region)
                            .map_err(Qwen4CudaBackendError::CudaDriver)
                    },
                )
                .unwrap();
        }

        stream.synchronize(&device).unwrap();
        cache.destroy(&device).unwrap();
        device.free_memory(allocation).unwrap();
        stream.destroy(&device).unwrap();
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }
}
