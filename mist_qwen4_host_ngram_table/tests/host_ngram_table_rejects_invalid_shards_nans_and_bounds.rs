use std::error::Error;
use std::fs::OpenOptions;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::slice;

use tempfile::TempDir;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_host_ngram_table::qwen4_host_ngram_table::Qwen4HostNgramTable;
use mist_qwen4_host_ngram_table::qwen4_host_ngram_table_error::Qwen4HostNgramTableError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_shard_writer::safetensors_shard_writer::SafetensorsShardWriter;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

fn build_invalid_cases_checkpoint() -> Result<InvalidCasesFixture, Box<dyn Error>> {
    let entries = vec![
        TensorSchemaEntry::new("good_shard".to_owned(), vec![2, 4], &F8E4m3Dtype),
        TensorSchemaEntry::new("nan_pos_shard".to_owned(), vec![2, 4], &F8E4m3Dtype),
        TensorSchemaEntry::new("nan_neg_shard".to_owned(), vec![2, 4], &F8E4m3Dtype),
        TensorSchemaEntry::new("unaligned_shard".to_owned(), vec![3], &F8E4m3Dtype),
        TensorSchemaEntry::new("wrong_dtype_shard".to_owned(), vec![2], &F32Dtype),
        TensorSchemaEntry::new("good_scale".to_owned(), vec![1], &F32Dtype),
        TensorSchemaEntry::new("zero_scale".to_owned(), vec![1], &F32Dtype),
        TensorSchemaEntry::new("wide_scale".to_owned(), vec![2], &F32Dtype),
    ];
    let directory = TempDir::new()?;
    let shard_path = directory.path().join("model.safetensors");
    let mut writer = SafetensorsShardWriter::create(&shard_path, &entries)?;
    writer.write_tensor("good_shard", &[0x10; 8])?;
    writer.write_tensor(
        "nan_pos_shard",
        &[0x10, 0x10, 0x7F, 0x10, 0x10, 0x10, 0x10, 0x10],
    )?;
    writer.write_tensor(
        "nan_neg_shard",
        &[0x10, 0x10, 0x10, 0xFF, 0x10, 0x10, 0x10, 0x10],
    )?;
    writer.write_tensor("unaligned_shard", &[0x10; 3])?;
    writer.write_tensor("wrong_dtype_shard", &[0; 8])?;
    writer.write_tensor("good_scale", &1.0_f32.to_le_bytes())?;
    writer.write_tensor("zero_scale", &0.0_f32.to_le_bytes())?;
    writer.write_tensor("wide_scale", &[0; 8])?;
    writer.finish()?;

    let schemas = ConsumedAndIgnoredTensorSchemas {
        consumed: TensorSchema { entries },
        ignored: TensorSchema {
            entries: Vec::new(),
        },
    };
    let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &schemas,
        slice::from_ref(&shard_path),
    )?;
    Ok(InvalidCasesFixture {
        directory,
        shard_path,
        checkpoint,
    })
}

struct InvalidCasesFixture {
    directory: TempDir,
    shard_path: PathBuf,
    checkpoint: ValidatedSafetensorsCheckpoint,
}

#[test]
fn host_ngram_table_rejects_invalid_shards_and_nans() {
    let InvalidCasesFixture {
        directory,
        checkpoint,
        ..
    } = build_invalid_cases_checkpoint().unwrap();
    let device = CudaDevice::open_only_visible().unwrap();
    let width = NonZeroUsize::new(4).unwrap();
    let max_tokens = NonZeroUsize::new(1).unwrap();

    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &[],
            "good_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::EmptyShardList)
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["good_shard".to_owned()],
            "missing_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::CheckpointTensorUnreadable { .. })
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["good_shard".to_owned()],
            "zero_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::WeightScaleInvalid { .. })
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["good_shard".to_owned()],
            "wide_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::WeightScaleInvalid { .. })
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["missing_shard".to_owned()],
            "good_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::CheckpointTensorUnreadable { .. })
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["wrong_dtype_shard".to_owned()],
            "good_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::ShardDtypeNotFp8E4m3 { .. })
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["unaligned_shard".to_owned()],
            "good_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::ShardByteLengthInvalid { .. })
    ));

    device.close().unwrap();
    drop(directory);
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn host_ngram_table_rejects_overflow_excessive_staging_and_truncated_reads() {
    let InvalidCasesFixture {
        directory,
        shard_path,
        checkpoint,
    } = build_invalid_cases_checkpoint().unwrap();
    let device = CudaDevice::open_only_visible().unwrap();
    let width = NonZeroUsize::new(4).unwrap();
    let max_tokens = NonZeroUsize::new(1).unwrap();

    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["good_shard".to_owned()],
            "good_scale",
            width,
            NonZeroUsize::MAX,
        ),
        Err(Qwen4HostNgramTableError::ByteSizeOverflow)
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["good_shard".to_owned()],
            "good_scale",
            width,
            NonZeroUsize::new(1_usize << 34).unwrap(),
        ),
        Err(Qwen4HostNgramTableError::CudaDriver(_))
    ));

    OpenOptions::new()
        .write(true)
        .open(&shard_path)
        .unwrap()
        .set_len(0)
        .unwrap();
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["good_shard".to_owned()],
            "good_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::CheckpointTensorUnreadable { .. })
    ));

    let scale_first_dir = TempDir::new().unwrap();
    let scale_first_path = scale_first_dir.path().join("scale_first.safetensors");
    let entries = vec![
        TensorSchemaEntry::new("a_scale".to_owned(), vec![1], &F32Dtype),
        TensorSchemaEntry::new("z_shard".to_owned(), vec![2, 4], &F8E4m3Dtype),
    ];
    let mut writer = SafetensorsShardWriter::create(&scale_first_path, &entries).unwrap();
    writer
        .write_tensor("a_scale", &1.0_f32.to_le_bytes())
        .unwrap();
    writer.write_tensor("z_shard", &[0x10; 8]).unwrap();
    writer.finish().unwrap();
    let schemas = ConsumedAndIgnoredTensorSchemas {
        consumed: TensorSchema { entries },
        ignored: TensorSchema {
            entries: Vec::new(),
        },
    };
    let scale_first_checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &schemas,
        slice::from_ref(&scale_first_path),
    )
    .unwrap();
    let scale_end = scale_first_checkpoint
        .tensor("a_scale")
        .unwrap()
        .byte_range
        .offset
        + 4;
    OpenOptions::new()
        .write(true)
        .open(&scale_first_path)
        .unwrap()
        .set_len(scale_end)
        .unwrap();
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &scale_first_checkpoint,
            &["z_shard".to_owned()],
            "a_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::CheckpointTensorUnreadable { .. })
    ));

    device.close().unwrap();
    drop(scale_first_dir);
    drop(directory);
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn host_ngram_table_rejects_fp8_nans_and_out_of_bounds_gathers() {
    let InvalidCasesFixture {
        directory,
        checkpoint,
        ..
    } = build_invalid_cases_checkpoint().unwrap();
    let device = CudaDevice::open_only_visible().unwrap();
    let width = NonZeroUsize::new(4).unwrap();
    let max_tokens = NonZeroUsize::new(1).unwrap();

    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["nan_pos_shard".to_owned()],
            "good_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::Fp8NanInShard {
            byte_offset: 2,
            byte: 0x7F,
            ..
        })
    ));
    assert!(matches!(
        Qwen4HostNgramTable::load_from_checkpoint(
            &device,
            &checkpoint,
            &["nan_neg_shard".to_owned()],
            "good_scale",
            width,
            max_tokens,
        ),
        Err(Qwen4HostNgramTableError::Fp8NanInShard {
            byte_offset: 3,
            byte: 0xFF,
            ..
        })
    ));

    let mut table = Qwen4HostNgramTable::load_from_checkpoint(
        &device,
        &checkpoint,
        &["good_shard".to_owned()],
        "good_scale",
        width,
        max_tokens,
    )
    .unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let event = CudaEvent::new(&device).unwrap();
    let device_buffer = device.allocate_memory(PLE_NGRAM_HEAD_COUNT * 4).unwrap();

    assert!(matches!(
        table.gather_and_enqueue_host_to_device(
            &device,
            &stream,
            &event,
            &device_buffer,
            &[[0; PLE_NGRAM_HEAD_COUNT], [0; PLE_NGRAM_HEAD_COUNT]],
        ),
        Err(Qwen4HostNgramTableError::StepTokenCountExceedsCapacity {
            token_count: 2,
            max_tokens_per_step: 1,
        })
    ));
    assert!(matches!(
        table.gather_and_enqueue_host_to_device(
            &device,
            &stream,
            &event,
            &device_buffer,
            &[[2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        ),
        Err(Qwen4HostNgramTableError::RowIndexOutOfBounds {
            row_index: 2,
            row_count: 2,
        })
    ));

    device.free_memory(device_buffer).unwrap();
    event.destroy(&device).unwrap();
    stream.destroy(&device).unwrap();
    table.free(&device).unwrap();
    device.close().unwrap();
    drop(directory);

    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
