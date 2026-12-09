use mist_torch_checkpoint_fixtures::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_fixtures::torch_archive_fixture_error::TorchArchiveFixtureError;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

use crate::kev_pointer_head_entry::KevPointerHeadEntry;
use crate::kev_pointer_head_tensor::KevPointerHeadTensor;

pub struct WrittenKevPointerHead;

impl WrittenKevPointerHead {
    /// # Errors
    ///
    /// Returns the [`TorchArchiveFixtureError`] of a head checkpoint that cannot be encoded or written.
    pub fn write(
        entries: &[KevPointerHeadEntry],
    ) -> Result<WrittenTorchArchive, TorchArchiveFixtureError> {
        let mut storages = Vec::new();
        let mut pickle = PickleBytes::default()
            .opcode(0x80)
            .raw(&[2])
            .opcode(b'}')
            .opcode(b'(');

        for entry in entries {
            pickle = Self::entry(pickle, entry, &mut storages);
        }

        pickle
            .opcode(b'u')
            .opcode(b'.')
            .bytes
            .and_then(|pickle_bytes| {
                WrittenTorchArchive::write_entries(&UncompressedZipEntry::torch_checkpoint(
                    pickle_bytes,
                    storages,
                ))
            })
    }

    fn entry(
        pickle: PickleBytes,
        entry: &KevPointerHeadEntry,
        storages: &mut Vec<UncompressedZipEntry>,
    ) -> PickleBytes {
        match entry {
            KevPointerHeadEntry::Head { tensors } => {
                let mut head = pickle
                    .bin_unicode("head")
                    .global("collections", "OrderedDict")
                    .opcode(b')')
                    .opcode(b'R')
                    .opcode(b'(');

                for tensor in tensors {
                    head = Self::tensor(head, tensor, storages);
                }

                head.opcode(b'u').opcode(b'}').opcode(b'b')
            }
            KevPointerHeadEntry::IntKeyed => pickle.bin_int1(7).bin_int1(1),
            KevPointerHeadEntry::IntValued { key } => pickle.bin_unicode(key).bin_int1(1),
            KevPointerHeadEntry::Temperature(temperature) => {
                pickle.bin_unicode("temperature").bin_float(*temperature)
            }
        }
    }

    fn tensor(
        pickle: PickleBytes,
        tensor: &KevPointerHeadTensor,
        storages: &mut Vec<UncompressedZipEntry>,
    ) -> PickleBytes {
        match tensor {
            KevPointerHeadTensor::Float {
                name,
                shape,
                values,
            } => {
                let storage_key = storages.len().to_string();
                let mut strides = vec![1_u16; shape.len()];
                let mut stride = 1_u16;

                for (dimension, slot) in shape.iter().zip(strides.iter_mut()).rev() {
                    *slot = stride;
                    stride = stride.saturating_mul(*dimension);
                }

                storages.push(UncompressedZipEntry::named(
                    &format!("head/data/{storage_key}"),
                    &values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<u8>>(),
                ));

                let mut encoded = pickle
                    .bin_unicode(name)
                    .global("torch._utils", "_rebuild_tensor_v2")
                    .opcode(b'(')
                    .opcode(b'(')
                    .bin_unicode("storage")
                    .global("torch", "FloatStorage")
                    .bin_unicode(&storage_key)
                    .bin_unicode("cpu")
                    .bin_int2(stride)
                    .opcode(b't')
                    .opcode(b'Q')
                    .bin_int1(0)
                    .opcode(b'(');

                for dimension in shape {
                    encoded = encoded.bin_int2(*dimension);
                }

                encoded = encoded.opcode(b't').opcode(b'(');

                for stride in strides {
                    encoded = encoded.bin_int2(stride);
                }

                encoded
                    .opcode(b't')
                    .opcode(0x89)
                    .global("collections", "OrderedDict")
                    .opcode(b')')
                    .opcode(b'R')
                    .opcode(b't')
                    .opcode(b'R')
            }
            KevPointerHeadTensor::IntValued { name } => pickle.bin_unicode(name).bin_int1(1),
        }
    }
}
