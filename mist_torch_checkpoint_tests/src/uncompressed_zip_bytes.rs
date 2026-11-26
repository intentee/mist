use crate::torch_archive_fixture_error::TorchArchiveFixtureError;
use crate::uncompressed_zip_entry::UncompressedZipEntry;

pub struct UncompressedZipBytes {
    pub bytes: Vec<u8>,
    pub central_directory_offset: usize,
}

impl UncompressedZipBytes {
    /// # Errors
    ///
    /// Returns [`TorchArchiveFixtureError::ZipFieldOverflow`] when a size or offset does not fit its zip field.
    pub fn encode(entries: &[UncompressedZipEntry]) -> Result<Self, TorchArchiveFixtureError> {
        let mut bytes = Vec::new();
        let mut central_directory = Vec::new();

        for UncompressedZipEntry { name, data } in entries {
            let local_header_offset = Self::field_u32(bytes.len())?;
            let data_size = Self::field_u32(data.len())?;
            let name_length = Self::field_u16(name.len())?;

            bytes.extend(0x0403_4b50_u32.to_le_bytes());
            bytes.extend([0; 10]);
            bytes.extend(0_u32.to_le_bytes());
            bytes.extend(data_size.to_le_bytes());
            bytes.extend(data_size.to_le_bytes());
            bytes.extend(name_length.to_le_bytes());
            bytes.extend(0_u16.to_le_bytes());
            bytes.extend(name);
            bytes.extend(data);
            central_directory.extend(0x0201_4b50_u32.to_le_bytes());
            central_directory.extend([0; 12]);
            central_directory.extend(0_u32.to_le_bytes());
            central_directory.extend(data_size.to_le_bytes());
            central_directory.extend(data_size.to_le_bytes());
            central_directory.extend(name_length.to_le_bytes());
            central_directory.extend([0; 12]);
            central_directory.extend(local_header_offset.to_le_bytes());
            central_directory.extend(name);
        }

        let central_directory_offset = bytes.len();
        let entry_count = Self::field_u16(entries.len())?;

        bytes.extend(&central_directory);
        bytes.extend(0x0605_4b50_u32.to_le_bytes());
        bytes.extend([0; 4]);
        bytes.extend(entry_count.to_le_bytes());
        bytes.extend(entry_count.to_le_bytes());
        bytes.extend(Self::field_u32(central_directory.len())?.to_le_bytes());
        bytes.extend(Self::field_u32(central_directory_offset)?.to_le_bytes());
        bytes.extend(0_u16.to_le_bytes());

        Ok(Self {
            bytes,
            central_directory_offset,
        })
    }

    #[must_use]
    pub fn with_bytes_at(mut self, offset: usize, replacement: &[u8]) -> Self {
        for (slot, byte) in self.bytes.iter_mut().skip(offset).zip(replacement) {
            *slot = *byte;
        }

        self
    }

    fn field_u16(value: usize) -> Result<u16, TorchArchiveFixtureError> {
        u16::try_from(value).map_err(TorchArchiveFixtureError::ZipFieldOverflow)
    }

    fn field_u32(value: usize) -> Result<u32, TorchArchiveFixtureError> {
        u32::try_from(value).map_err(TorchArchiveFixtureError::ZipFieldOverflow)
    }
}
