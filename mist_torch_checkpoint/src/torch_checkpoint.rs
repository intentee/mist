use std::fs;
use std::path::Path;

use crate::pickle_value::PickleValue;
use crate::torch_checkpoint_error::TorchCheckpointError;
use crate::uncompressed_zip_archive::UncompressedZipArchive;
use crate::unpickler::Unpickler;

#[derive(Clone, Debug, PartialEq)]
pub struct TorchCheckpoint {
    pub root: PickleValue,
}

impl TorchCheckpoint {
    /// # Errors
    ///
    /// Returns the [`TorchCheckpointError`] of an archive that cannot be read, that is not a stored zip of a little-endian checkpoint, or whose pickle does anything but rebuild tensors.
    pub fn read(path: &Path, record_directory: &str) -> Result<Self, TorchCheckpointError> {
        let archive = fs::read(path)
            .map_err(|source| TorchCheckpointError::ArchiveNotReadable {
                path: path.to_path_buf(),
                source,
            })
            .and_then(UncompressedZipArchive::parse)?;
        let byte_order = archive.entry(&format!("{record_directory}/byteorder"))?;

        if byte_order != b"little" {
            return Err(TorchCheckpointError::ByteOrderUnsupported {
                byte_order: byte_order.to_vec(),
            });
        }

        archive
            .entry(&format!("{record_directory}/data.pkl"))
            .and_then(|pickle_bytes| Unpickler::new(&archive, record_directory).run(pickle_bytes))
            .map(|root| Self { root })
    }
}
