use std::collections::BTreeMap;
use std::ops::Range;

use crate::torch_checkpoint_error::TorchCheckpointError;

/// The central file header signature (PKWARE `APPNOTE.TXT` 6.3.10, section 4.3.12).
const CENTRAL_DIRECTORY_ENTRY_SIGNATURE: u32 = 0x0201_4b50;
/// The end of central directory signature (PKWARE `APPNOTE.TXT` 6.3.10, section 4.3.16).
const END_OF_CENTRAL_DIRECTORY_SIGNATURE: u32 = 0x0605_4b50;
/// The local file header signature (PKWARE `APPNOTE.TXT` 6.3.10, section 4.3.7).
const LOCAL_HEADER_SIGNATURE: u32 = 0x0403_4b50;
/// Bit 0 of the general purpose bit flag, set for an encrypted file (PKWARE `APPNOTE.TXT` 6.3.10, section 4.4.4).
const ENCRYPTED_FLAG: u16 = 1;
/// The compression method of a file stored without compression (PKWARE `APPNOTE.TXT` 6.3.10, section 4.4.5).
const STORED_COMPRESSION_METHOD: u16 = 0;

struct CentralDirectoryEntry<'archive> {
    name_bytes: &'archive [u8],
    flags: u16,
    compression_method: u16,
    stored_size: usize,
    local_header_offset: usize,
    next_entry_offset: usize,
}

/// A zip archive whose entries are stored uncompressed, read as PKWARE's APPNOTE.TXT 6.3.10 lays it out: the 22-byte end of central directory record (4.3.16), 46-byte central directory headers (4.3.12) and 30-byte local file headers (4.3.7).
pub struct UncompressedZipArchive {
    bytes: Vec<u8>,
    entry_ranges: BTreeMap<String, Range<usize>>,
}

impl UncompressedZipArchive {
    pub fn parse(bytes: Vec<u8>) -> Result<Self, TorchCheckpointError> {
        let &[
            _,
            _,
            _,
            _,
            d0,
            d1,
            c0,
            c1,
            e0,
            e1,
            t0,
            t1,
            z0,
            z1,
            z2,
            z3,
            o0,
            o1,
            o2,
            o3,
            _,
            _,
        ] = bytes
            .last_chunk::<22>()
            .filter(|&&[s0, s1, s2, s3, .., k0, k1]| {
                u32::from_le_bytes([s0, s1, s2, s3]) == END_OF_CENTRAL_DIRECTORY_SIGNATURE
                    && u16::from_le_bytes([k0, k1]) == 0
            })
            .ok_or(TorchCheckpointError::ZipEndOfCentralDirectoryMissing)?;
        let entry_count = u16::from_le_bytes([t0, t1]);

        if u16::from_le_bytes([d0, d1]) != 0
            || u16::from_le_bytes([c0, c1]) != 0
            || u16::from_le_bytes([e0, e1]) != entry_count
        {
            return Err(TorchCheckpointError::ZipSpansMultipleDisks);
        }

        if entry_count == u16::MAX
            || u32::from_le_bytes([z0, z1, z2, z3]) == u32::MAX
            || u32::from_le_bytes([o0, o1, o2, o3]) == u32::MAX
        {
            return Err(TorchCheckpointError::Zip64Unsupported);
        }

        let mut entry_ranges = BTreeMap::new();
        let mut entry_offset = u32::from_le_bytes([o0, o1, o2, o3]) as usize;

        for entry_index in 0..usize::from(entry_count) {
            let CentralDirectoryEntry {
                name_bytes,
                flags,
                compression_method,
                stored_size,
                local_header_offset,
                next_entry_offset,
            } = Self::central_directory_entry(&bytes, entry_offset)
                .ok_or(TorchCheckpointError::ZipCentralDirectoryEntryMalformed { entry_index })?;
            let name = String::from_utf8(name_bytes.to_vec()).map_err(|source| {
                TorchCheckpointError::ZipEntryNameNotUtf8 {
                    entry_index,
                    source,
                }
            })?;

            if flags & ENCRYPTED_FLAG != 0 {
                return Err(TorchCheckpointError::ZipEntryEncrypted { name });
            }

            if compression_method != STORED_COMPRESSION_METHOD {
                return Err(TorchCheckpointError::ZipEntryCompressed {
                    name,
                    compression_method,
                });
            }

            let data_range =
                Self::entry_data_range(&bytes, &name, local_header_offset, stored_size)?;

            if entry_ranges.contains_key(&name) {
                return Err(TorchCheckpointError::ZipEntryDuplicated { name });
            }

            entry_ranges.insert(name, data_range);
            entry_offset = next_entry_offset;
        }

        Ok(Self {
            bytes,
            entry_ranges,
        })
    }

    pub fn entry(&self, name: &str) -> Result<&[u8], TorchCheckpointError> {
        self.entry_ranges
            .get(name)
            .and_then(|data_range| self.bytes.get(data_range.clone()))
            .ok_or_else(|| TorchCheckpointError::ZipEntryMissing {
                name: name.to_owned(),
            })
    }

    fn central_directory_entry(
        bytes: &[u8],
        entry_offset: usize,
    ) -> Option<CentralDirectoryEntry<'_>> {
        bytes
            .get(entry_offset..)
            .and_then(<[u8]>::first_chunk::<46>)
            .and_then(
                |&[
                    s0,
                    s1,
                    s2,
                    s3,
                    _,
                    _,
                    _,
                    _,
                    f0,
                    f1,
                    m0,
                    m1,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    p0,
                    p1,
                    p2,
                    p3,
                    u0,
                    u1,
                    u2,
                    u3,
                    n0,
                    n1,
                    x0,
                    x1,
                    k0,
                    k1,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    o0,
                    o1,
                    o2,
                    o3,
                ]| {
                    let stored_size = u32::from_le_bytes([p0, p1, p2, p3]);
                    let name_offset = entry_offset.saturating_add(46);
                    let name_end =
                        name_offset.saturating_add(usize::from(u16::from_le_bytes([n0, n1])));

                    (u32::from_le_bytes([s0, s1, s2, s3]) == CENTRAL_DIRECTORY_ENTRY_SIGNATURE
                        && stored_size == u32::from_le_bytes([u0, u1, u2, u3]))
                    .then(|| bytes.get(name_offset..name_end))
                    .flatten()
                    .map(|name_bytes| CentralDirectoryEntry {
                        name_bytes,
                        flags: u16::from_le_bytes([f0, f1]),
                        compression_method: u16::from_le_bytes([m0, m1]),
                        stored_size: stored_size as usize,
                        local_header_offset: u32::from_le_bytes([o0, o1, o2, o3]) as usize,
                        next_entry_offset: name_end
                            .saturating_add(usize::from(u16::from_le_bytes([x0, x1])))
                            .saturating_add(usize::from(u16::from_le_bytes([k0, k1]))),
                    })
                },
            )
    }

    fn entry_data_range(
        bytes: &[u8],
        name: &str,
        local_header_offset: usize,
        stored_size: usize,
    ) -> Result<Range<usize>, TorchCheckpointError> {
        let data_offset = bytes
            .get(local_header_offset..)
            .and_then(<[u8]>::first_chunk::<30>)
            .and_then(|&[s0, s1, s2, s3, .., n0, n1, x0, x1]| {
                let name_offset = local_header_offset.saturating_add(30);
                let name_end =
                    name_offset.saturating_add(usize::from(u16::from_le_bytes([n0, n1])));

                (u32::from_le_bytes([s0, s1, s2, s3]) == LOCAL_HEADER_SIGNATURE
                    && bytes.get(name_offset..name_end) == Some(name.as_bytes()))
                .then(|| name_end.saturating_add(usize::from(u16::from_le_bytes([x0, x1]))))
            })
            .ok_or_else(|| TorchCheckpointError::ZipLocalHeaderMalformed {
                name: name.to_owned(),
            })?;
        let data_end = data_offset.saturating_add(stored_size);

        if data_end > bytes.len() {
            return Err(TorchCheckpointError::ZipEntryDataOutsideFile {
                name: name.to_owned(),
            });
        }

        Ok(data_offset..data_end)
    }
}
