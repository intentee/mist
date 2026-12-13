use std::ops::Range;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::thread;
use std::thread::JoinHandle;

use mist_cuda_driver_api::cuda_pinned_host_atomic_buffer::CudaPinnedHostAtomicBuffer;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

use crate::qwen4_host_ngram_table_error::Qwen4HostNgramTableError;

const SINGLE_THREAD_GATHER_MAX_TOKENS: usize = 32;

fn gather_range_into_pinned(
    table_bytes: &[u8],
    pinned_staging: &CudaPinnedHostAtomicBuffer,
    row_byte_width: usize,
    destination_offset_bytes: usize,
    token_row_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
    token_range: Range<usize>,
    token_scratch: &mut [u8],
) -> Result<(), Qwen4HostNgramTableError> {
    let token_stride = PLE_NGRAM_HEAD_COUNT.saturating_mul(row_byte_width);
    let first_token = token_range.start;
    let direct_word_copy = row_byte_width.is_multiple_of(size_of::<u64>());

    for (local_offset, row_ids) in token_row_ids
        .get(token_range)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let token_dst_offset = destination_offset_bytes.saturating_add(
            first_token
                .saturating_add(local_offset)
                .saturating_mul(token_stride),
        );
        if direct_word_copy {
            for (head_index, &row_index) in row_ids.iter().enumerate() {
                let src_start = usize::try_from(row_index)
                    .unwrap_or(0)
                    .saturating_mul(row_byte_width);
                let src_end = src_start.saturating_add(row_byte_width);
                let row_dst_offset =
                    token_dst_offset.saturating_add(head_index.saturating_mul(row_byte_width));
                let src_row = table_bytes.get(src_start..src_end).unwrap_or_default();
                pinned_staging
                    .write_aligned_words(row_dst_offset, src_row)
                    .map_err(Qwen4HostNgramTableError::CudaDriver)?;
            }
        } else {
            for (destination_row, &row_index) in token_scratch
                .chunks_exact_mut(row_byte_width)
                .zip(row_ids.iter())
            {
                let src_start = usize::try_from(row_index)
                    .unwrap_or(0)
                    .saturating_mul(row_byte_width);
                for (dst_byte, &src_byte) in destination_row
                    .iter_mut()
                    .zip(table_bytes.get(src_start..).unwrap_or_default())
                {
                    *dst_byte = src_byte;
                }
            }
            pinned_staging
                .write_aligned_words(token_dst_offset, token_scratch)
                .map_err(Qwen4HostNgramTableError::CudaDriver)?;
        }
    }

    Ok(())
}

fn worker_loop(
    worker_index: usize,
    SharedPoolState {
        dispatch,
        work_ready,
        work_done,
    }: &SharedPoolState,
    table_bytes: &[u8],
    pinned_staging: &CudaPinnedHostAtomicBuffer,
    row_byte_width: usize,
) {
    let mut seen_generation = 0_u64;
    let mut token_scratch = vec![0_u8; PLE_NGRAM_HEAD_COUNT.saturating_mul(row_byte_width)];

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

        let token_count = row_ids.len();
        let tokens_per_worker = token_count.div_ceil(active_worker_count.max(1));
        let first_token = worker_index
            .saturating_mul(tokens_per_worker)
            .min(token_count);
        let end_token = first_token
            .saturating_add(tokens_per_worker)
            .min(token_count);

        let worker_result = gather_range_into_pinned(
            table_bytes,
            pinned_staging,
            row_byte_width,
            destination_offset_bytes,
            &row_ids,
            first_token..end_token,
            &mut token_scratch,
        );

        let mut guard = dispatch.lock().unwrap_or_else(PoisonError::into_inner);
        if let Err(error) = worker_result
            && guard.first_error.is_none()
        {
            guard.first_error = Some(error);
        }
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
    first_error: Option<Qwen4HostNgramTableError>,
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
    table_bytes: Arc<Vec<u8>>,
    pinned_staging: Arc<CudaPinnedHostAtomicBuffer>,
    row_byte_width: usize,
    single_thread_scratch: Vec<u8>,
    workers: Vec<JoinHandle<()>>,
}

impl PleGatherPool {
    pub fn new(
        table_bytes: Arc<Vec<u8>>,
        pinned_staging: Arc<CudaPinnedHostAtomicBuffer>,
        row_byte_width: usize,
        worker_count: usize,
    ) -> Self {
        let target_workers = if worker_count > 1 { worker_count } else { 0 };
        let shared = Arc::new(SharedPoolState {
            dispatch: Mutex::new(GatherDispatch {
                generation: 0,
                shutdown: false,
                destination_offset_bytes: 0,
                active_worker_count: 0,
                total_worker_count: 0,
                completed_worker_count: 0,
                token_row_ids: Arc::from([]),
                first_error: None,
            }),
            work_ready: Condvar::new(),
            work_done: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(target_workers);
        for _ in 0..target_workers {
            let worker_index = workers.len();
            let worker_shared = Arc::clone(&shared);
            let worker_table = Arc::clone(&table_bytes);
            let worker_pinned = Arc::clone(&pinned_staging);
            workers.extend(
                thread::Builder::new()
                    .name(format!("mist-ple-{worker_index}"))
                    .spawn(move || {
                        worker_loop(
                            worker_index,
                            &worker_shared,
                            &worker_table,
                            &worker_pinned,
                            row_byte_width,
                        );
                    })
                    .ok(),
            );
        }
        shared
            .dispatch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .total_worker_count = workers.len();

        Self {
            shared,
            table_bytes,
            pinned_staging,
            row_byte_width,
            single_thread_scratch: vec![0_u8; PLE_NGRAM_HEAD_COUNT.saturating_mul(row_byte_width)],
            workers,
        }
    }

    pub fn gather(
        &mut self,
        destination_offset_bytes: usize,
        token_row_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
    ) -> Result<(), Qwen4HostNgramTableError> {
        let token_count = token_row_ids.len();
        if token_count <= SINGLE_THREAD_GATHER_MAX_TOKENS || self.workers.len() <= 1 {
            return gather_range_into_pinned(
                &self.table_bytes,
                &self.pinned_staging,
                self.row_byte_width,
                destination_offset_bytes,
                token_row_ids,
                0..token_count,
                &mut self.single_thread_scratch,
            );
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
        guard.first_error = None;
        guard.generation = guard.generation.wrapping_add(1);
        self.shared.work_ready.notify_all();

        while guard.completed_worker_count < total_workers {
            guard = self
                .shared
                .work_done
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        let result = guard.first_error.take().map_or(Ok(()), Err);
        drop(guard);
        result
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
    use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
    use mist_cuda_driver_api::cuda_pinned_host_atomic_buffer::CudaPinnedHostAtomicBuffer;
    use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

    use super::PleGatherPool;
    use crate::qwen4_host_ngram_table_error::Qwen4HostNgramTableError;

    #[test]
    fn single_and_multi_worker_gather_produce_identical_bytes_and_propagate_bounds_errors() {
        let device = CudaDevice::open_only_visible().unwrap();
        let row_byte_width = 16_usize;
        let row_count = 32_usize;
        let table_byte_count = row_count.saturating_mul(row_byte_width);
        let token_count = 36_usize;
        let staging_bytes = token_count
            .saturating_mul(PLE_NGRAM_HEAD_COUNT)
            .saturating_mul(row_byte_width);
        let total_staging_words =
            NonZeroUsize::new(staging_bytes.saturating_mul(2) / size_of::<u64>()).unwrap();

        let table_bytes: Vec<u8> = (0..table_byte_count)
            .map(|byte_index| u8::try_from(byte_index % 251).unwrap_or(0))
            .collect();
        let table = Arc::new(table_bytes);
        let pinned =
            Arc::new(CudaPinnedHostAtomicBuffer::new(&device, total_staging_words).unwrap());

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
            PleGatherPool::new(Arc::clone(&table), Arc::clone(&pinned), row_byte_width, 1);
        let mut multi_pool =
            PleGatherPool::new(Arc::clone(&table), Arc::clone(&pinned), row_byte_width, 4);
        let first_offset = 0_usize;
        let second_offset = staging_bytes;

        single_pool.gather(first_offset, &token_row_ids).unwrap();
        multi_pool.gather(second_offset, &token_row_ids).unwrap();

        let first_slice = pinned
            .copy_aligned_bytes(first_offset, staging_bytes)
            .unwrap();
        let second_slice = pinned
            .copy_aligned_bytes(second_offset, staging_bytes)
            .unwrap();
        assert_eq!(first_slice, second_slice);

        let narrow_width = 4_usize;
        let narrow_table = Arc::new(
            (0..row_count.saturating_mul(narrow_width))
                .map(|byte_index| u8::try_from(byte_index % 239).unwrap_or(0))
                .collect::<Vec<u8>>(),
        );
        let narrow_bytes = PLE_NGRAM_HEAD_COUNT.saturating_mul(narrow_width);
        let mut narrow_pool =
            PleGatherPool::new(narrow_table, Arc::clone(&pinned), narrow_width, 1);
        narrow_pool
            .gather(0, token_row_ids.get(..1).unwrap_or(&[]))
            .unwrap();
        assert_eq!(
            pinned.copy_aligned_bytes(0, narrow_bytes).unwrap().len(),
            narrow_bytes
        );
        assert!(matches!(
            narrow_pool.gather(
                staging_bytes.saturating_mul(2),
                token_row_ids.get(..1).unwrap_or(&[])
            ),
            Err(Qwen4HostNgramTableError::CudaDriver(
                CudaDriverError::PinnedHostRangeOutOfBounds { .. }
            ))
        ));

        assert!(matches!(
            multi_pool.gather(staging_bytes.saturating_mul(2), &token_row_ids),
            Err(Qwen4HostNgramTableError::CudaDriver(
                CudaDriverError::PinnedHostRangeOutOfBounds { .. }
            ))
        ));

        narrow_pool.shutdown();
        single_pool.shutdown();
        multi_pool.shutdown();
        drop(narrow_pool);
        drop(single_pool);
        drop(multi_pool);
        Arc::try_unwrap(pinned).unwrap().free(&device).unwrap();
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }
}
