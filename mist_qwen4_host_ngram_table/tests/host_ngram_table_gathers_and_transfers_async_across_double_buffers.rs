use std::error::Error;
use std::num::NonZeroUsize;

use tempfile::TempDir;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_host_ngram_table::qwen4_host_ngram_table::Qwen4HostNgramTable;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_shard_writer::safetensors_shard_writer::SafetensorsShardWriter;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

fn build_two_shard_checkpoint() -> Result<TwoShardFixture, Box<dyn Error>> {
    let shard0_bytes: Vec<u8> = (0_u8..32_u8).map(|value| value & 0x7E).collect();
    let shard1_bytes: Vec<u8> = (32_u8..64_u8).map(|value| value & 0x7E).collect();
    let scale_bytes = 0.25_f32.to_le_bytes();

    let entries = vec![
        TensorSchemaEntry::new("shard_0".to_owned(), vec![8, 4], &F8E4m3Dtype),
        TensorSchemaEntry::new("shard_1".to_owned(), vec![8, 4], &F8E4m3Dtype),
        TensorSchemaEntry::new("weight_scale".to_owned(), vec![1], &F32Dtype),
    ];
    let directory = TempDir::new()?;
    let shard_path = directory.path().join("model.safetensors");
    let mut writer = SafetensorsShardWriter::create(&shard_path, &entries)?;
    writer.write_tensor("shard_0", &shard0_bytes)?;
    writer.write_tensor("shard_1", &shard1_bytes)?;
    writer.write_tensor("weight_scale", &scale_bytes)?;
    writer.finish()?;

    let schemas = ConsumedAndIgnoredTensorSchemas {
        consumed: TensorSchema { entries },
        ignored: TensorSchema {
            entries: Vec::new(),
        },
    };
    let checkpoint =
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(&schemas, &[shard_path])?;
    let full_table: Vec<u8> = shard0_bytes
        .iter()
        .chain(shard1_bytes.iter())
        .copied()
        .collect();
    Ok(TwoShardFixture {
        directory,
        checkpoint,
        full_table,
    })
}

fn run_async_gather_step(
    TransferContext {
        device,
        table,
        transfer_stream,
        compute_stream,
        ple_ready_event,
        device_buffer,
        readback,
        full_table,
        row_width,
    }: &mut TransferContext<'_>,
    step_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
) -> Result<GatherComparison, Box<dyn Error>> {
    let byte_count = step_ids
        .len()
        .saturating_mul(PLE_NGRAM_HEAD_COUNT)
        .saturating_mul(*row_width);
    table.gather_and_enqueue_host_to_device(
        device,
        transfer_stream,
        ple_ready_event,
        device_buffer,
        step_ids,
    )?;
    compute_stream.wait_event(device, ple_ready_event)?;
    compute_stream.copy_device_to_pinned_host_async(
        device,
        device_buffer,
        0,
        readback,
        0,
        byte_count,
    )?;
    compute_stream.synchronize(device)?;

    let mut expected = Vec::with_capacity(byte_count);
    for row_set in step_ids {
        for &row_index in row_set {
            let start = usize::try_from(row_index)?.saturating_mul(*row_width);
            let end = start.saturating_add(*row_width);
            let row = full_table
                .get(start..end)
                .ok_or("row slice out of bounds")?;
            expected.extend_from_slice(row);
        }
    }
    let actual = readback
        .as_slice()
        .get(..byte_count)
        .ok_or("readback slice out of bounds")?
        .to_vec();
    Ok(GatherComparison { actual, expected })
}

struct TwoShardFixture {
    directory: TempDir,
    checkpoint: ValidatedSafetensorsCheckpoint,
    full_table: Vec<u8>,
}

struct GatherComparison {
    actual: Vec<u8>,
    expected: Vec<u8>,
}

struct TransferContext<'handles> {
    device: &'handles CudaDevice,
    table: &'handles mut Qwen4HostNgramTable,
    transfer_stream: &'handles CudaStream,
    compute_stream: &'handles CudaStream,
    ple_ready_event: &'handles CudaEvent,
    device_buffer: &'handles CudaDeviceRegion,
    readback: &'handles mut CudaPinnedHostAllocation,
    full_table: &'handles [u8],
    row_width: usize,
}

#[test]
fn host_ngram_table_gathers_and_transfers_async_across_double_buffers() {
    let row_width = 4_usize;
    let TwoShardFixture {
        directory,
        checkpoint,
        full_table,
    } = build_two_shard_checkpoint().unwrap();

    let device = CudaDevice::open_only_visible().unwrap();
    let mut table = Qwen4HostNgramTable::load_from_checkpoint(
        &device,
        &checkpoint,
        &["shard_0".to_owned(), "shard_1".to_owned()],
        "weight_scale",
        NonZeroUsize::new(row_width).unwrap(),
        NonZeroUsize::new(4).unwrap(),
    )
    .unwrap();

    assert_eq!(table.row_count(), 16);
    assert!((table.weight_scale() - 0.25_f32).abs() < f32::EPSILON);
    assert_eq!(
        table.total_host_memory_bytes(),
        64 + 2 * 4 * PLE_NGRAM_HEAD_COUNT * row_width
    );

    let transfer_stream = CudaStream::new(&device).unwrap();
    let compute_stream = CudaStream::new(&device).unwrap();
    let ple_ready_event = CudaEvent::new(&device).unwrap();
    let max_bytes = 4 * PLE_NGRAM_HEAD_COUNT * row_width;
    let device_buffer = device.allocate_memory(max_bytes).unwrap();
    let mut readback =
        CudaPinnedHostAllocation::new(&device, NonZeroUsize::new(max_bytes).unwrap()).unwrap();

    let mut context = TransferContext {
        device: &device,
        table: &mut table,
        transfer_stream: &transfer_stream,
        compute_stream: &compute_stream,
        ple_ready_event: &ple_ready_event,
        device_buffer: &device_buffer,
        readback: &mut readback,
        full_table: &full_table,
        row_width,
    };

    let step1_ids = [[0_u64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]];
    let GatherComparison {
        actual: actual_step1,
        expected: expected_step1,
    } = run_async_gather_step(&mut context, &step1_ids).unwrap();
    assert_eq!(actual_step1, expected_step1);

    let step2_ids = [
        [15_u64, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15],
        [7, 7, 7, 7, 8, 8, 8, 8, 0, 0, 0, 0, 15, 15, 15, 15],
        [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
    ];
    let GatherComparison {
        actual: actual_step2,
        expected: expected_step2,
    } = run_async_gather_step(&mut context, &step2_ids).unwrap();
    assert_eq!(actual_step2, expected_step2);

    table
        .gather_and_enqueue_host_to_device(
            &device,
            &transfer_stream,
            &ple_ready_event,
            &device_buffer,
            &[],
        )
        .unwrap();
    transfer_stream.synchronize(&device).unwrap();

    readback.free(&device).unwrap();
    device.free_memory(device_buffer).unwrap();
    ple_ready_event.destroy(&device).unwrap();
    compute_stream.destroy(&device).unwrap();
    transfer_stream.destroy(&device).unwrap();
    table.free(&device).unwrap();
    device.close().unwrap();
    drop(directory);

    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
