use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::thread;
use std::thread::JoinHandle;

use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

const SINGLE_THREAD_GATHER_MAX_TOKENS: usize = 8;

fn gather_range_into_pinned(
    pinned_memory: &CudaPinnedHostAllocation,
    table_byte_count: usize,
    row_byte_width: usize,
    destination_offset_bytes: usize,
    token_row_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
    first_token: usize,
    end_token: usize,
) {
    let table_bytes = pinned_memory
        .as_slice()
        .get(..table_byte_count)
        .unwrap_or(&[]);
    let token_stride = PLE_NGRAM_HEAD_COUNT.saturating_mul(row_byte_width);

    for (local_offset, row_ids) in token_row_ids
        .get(first_token..end_token)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let token_dst_offset = destination_offset_bytes.saturating_add(
            first_token
                .saturating_add(local_offset)
                .saturating_mul(token_stride),
        );
        for (head_index, &row_index) in row_ids.iter().enumerate() {
            let src_start = usize::try_from(row_index)
                .unwrap_or(0)
                .saturating_mul(row_byte_width);
            let dst_offset =
                token_dst_offset.saturating_add(head_index.saturating_mul(row_byte_width));
            let source_row = table_bytes
                .get(src_start..src_start.saturating_add(row_byte_width))
                .unwrap_or(&[]);
            let _: Result<(), _> = pinned_memory.write_disjoint_range(dst_offset, source_row);
        }
    }
}

fn worker_loop(
    worker_index: usize,
    SharedPoolState {
        dispatch,
        work_ready,
        work_done,
    }: &SharedPoolState,
    pinned_memory: &CudaPinnedHostAllocation,
    table_byte_count: usize,
    row_byte_width: usize,
) {
    let mut seen_generation = 0_u64;

    loop {
        let (active_worker_count, total_worker_count, destination_offset_bytes, row_ids) = {
            let mut guard = dispatch.lock().unwrap_or_else(PoisonError::into_inner);
            while !guard.shutdown && guard.generation == seen_generation {
                guard = work_ready
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if guard.shutdown {
                return;
            }
            seen_generation = guard.generation;
            (
                guard.active_worker_count,
                guard.total_worker_count,
                guard.destination_offset_bytes,
                Arc::clone(&guard.token_row_ids),
            )
        };

        if worker_index < active_worker_count {
            let token_count = row_ids.len();
            let tokens_per_worker = token_count.div_ceil(active_worker_count);
            let first_token = worker_index.saturating_mul(tokens_per_worker);
            let end_token = first_token
                .saturating_add(tokens_per_worker)
                .min(token_count);

            gather_range_into_pinned(
                pinned_memory,
                table_byte_count,
                row_byte_width,
                destination_offset_bytes,
                &row_ids,
                first_token,
                end_token,
            );
        }

        let mut guard = dispatch.lock().unwrap_or_else(PoisonError::into_inner);
        guard.completed_worker_count = guard.completed_worker_count.saturating_add(1);
        if guard.completed_worker_count >= total_worker_count {
            work_done.notify_one();
        }
    }
}

#[derive(Debug)]
struct GatherDispatch {
    generation: u64,
    shutdown: bool,
    destination_offset_bytes: usize,
    active_worker_count: usize,
    total_worker_count: usize,
    completed_worker_count: usize,
    token_row_ids: Arc<[[u64; PLE_NGRAM_HEAD_COUNT]]>,
}

#[derive(Debug)]
struct SharedPoolState {
    dispatch: Mutex<GatherDispatch>,
    work_ready: Condvar,
    work_done: Condvar,
}

#[derive(Debug)]
pub struct PleGatherPool {
    shared: Arc<SharedPoolState>,
    pinned_memory: Arc<CudaPinnedHostAllocation>,
    table_byte_count: usize,
    row_byte_width: usize,
    workers: Vec<JoinHandle<()>>,
}

impl PleGatherPool {
    pub fn new(
        pinned_memory: Arc<CudaPinnedHostAllocation>,
        table_byte_count: usize,
        row_byte_width: usize,
        worker_count: usize,
    ) -> Self {
        let spawned_workers = if worker_count > 1 { worker_count } else { 0 };
        let shared = Arc::new(SharedPoolState {
            dispatch: Mutex::new(GatherDispatch {
                generation: 0,
                shutdown: false,
                destination_offset_bytes: 0,
                active_worker_count: 0,
                total_worker_count: spawned_workers,
                completed_worker_count: 0,
                token_row_ids: Arc::from([]),
            }),
            work_ready: Condvar::new(),
            work_done: Condvar::new(),
        });

        let workers: Vec<JoinHandle<()>> = (0..spawned_workers)
            .filter_map(|worker_index| {
                let worker_shared = Arc::clone(&shared);
                let worker_pinned = Arc::clone(&pinned_memory);
                thread::Builder::new()
                    .name(format!("mist-ple-{worker_index}"))
                    .spawn(move || {
                        worker_loop(
                            worker_index,
                            &worker_shared,
                            &worker_pinned,
                            table_byte_count,
                            row_byte_width,
                        );
                    })
                    .ok()
            })
            .collect();
        shared
            .dispatch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .total_worker_count = workers.len();

        Self {
            shared,
            pinned_memory,
            table_byte_count,
            row_byte_width,
            workers,
        }
    }

    pub fn gather(
        &self,
        destination_offset_bytes: usize,
        token_row_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
    ) {
        let token_count = token_row_ids.len();
        if token_count <= SINGLE_THREAD_GATHER_MAX_TOKENS || self.workers.len() <= 1 {
            gather_range_into_pinned(
                &self.pinned_memory,
                self.table_byte_count,
                self.row_byte_width,
                destination_offset_bytes,
                token_row_ids,
                0,
                token_count,
            );
            return;
        }

        let total_workers = self.workers.len();
        let active_worker_count = total_workers.min(token_count);
        let mut guard = self
            .shared
            .dispatch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.token_row_ids = Arc::from(token_row_ids);
        guard.destination_offset_bytes = destination_offset_bytes;
        guard.active_worker_count = active_worker_count;
        guard.completed_worker_count = 0;
        guard.generation = guard.generation.wrapping_add(1);
        self.shared.work_ready.notify_all();

        while guard.completed_worker_count < total_workers {
            guard = self
                .shared
                .work_done
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        drop(guard);
    }

    pub fn shutdown(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let mut guard = self
                .shared
                .dispatch
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.shutdown = true;
            drop(guard);
            self.shared.work_ready.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _: Result<(), _> = handle.join();
        }
    }
}

impl Drop for PleGatherPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use mist_cuda_driver_api::cuda_device::CudaDevice;
    use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
    use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

    use super::PleGatherPool;

    #[test]
    fn single_and_multi_worker_gather_produce_identical_bytes_for_large_batches() {
        let device = CudaDevice::open_only_visible().unwrap();
        let row_byte_width = 16_usize;
        let row_count = 32_usize;
        let table_byte_count = row_count.saturating_mul(row_byte_width);
        let token_count = 12_usize;
        let staging_bytes = token_count
            .saturating_mul(PLE_NGRAM_HEAD_COUNT)
            .saturating_mul(row_byte_width);
        let total_bytes =
            NonZeroUsize::new(table_byte_count.saturating_add(staging_bytes.saturating_mul(2)))
                .unwrap();

        let mut pinned = CudaPinnedHostAllocation::new(&device, total_bytes).unwrap();
        for (byte_index, slot) in pinned
            .as_mut_slice()
            .iter_mut()
            .take(table_byte_count)
            .enumerate()
        {
            *slot = u8::try_from(byte_index % 251).unwrap_or(0);
        }
        let pinned = Arc::new(pinned);

        let token_row_ids: Vec<[u64; PLE_NGRAM_HEAD_COUNT]> = (0..token_count)
            .map(|token| {
                let mut heads = [0_u64; PLE_NGRAM_HEAD_COUNT];
                for (head, slot) in heads.iter_mut().enumerate() {
                    *slot =
                        u64::try_from((token.saturating_mul(7).saturating_add(head)) % row_count)
                            .unwrap_or(0);
                }
                heads
            })
            .collect();

        let mut single_pool =
            PleGatherPool::new(Arc::clone(&pinned), table_byte_count, row_byte_width, 1);
        let mut multi_pool =
            PleGatherPool::new(Arc::clone(&pinned), table_byte_count, row_byte_width, 4);
        let first_offset = table_byte_count;
        let second_offset = table_byte_count.saturating_add(staging_bytes);

        single_pool.gather(first_offset, &token_row_ids);
        multi_pool.gather(second_offset, &token_row_ids);

        let first_slice = pinned
            .as_slice()
            .get(first_offset..first_offset.saturating_add(staging_bytes))
            .unwrap();
        let second_slice = pinned
            .as_slice()
            .get(second_offset..second_offset.saturating_add(staging_bytes))
            .unwrap();
        assert_eq!(first_slice, second_slice);

        single_pool.shutdown();
        multi_pool.shutdown();
        drop(single_pool);
        drop(multi_pool);
        Arc::try_unwrap(pinned).unwrap().free(&device).unwrap();
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }
}
