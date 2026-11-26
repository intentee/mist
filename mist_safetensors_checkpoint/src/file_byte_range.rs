use std::fs::File;
use std::io;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::slice;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileByteRange {
    pub offset: u64,
    pub length: u64,
}

impl FileByteRange {
    /// # Errors
    ///
    /// Returns the [`io::Error`] of a range that does not fit in memory or that the file does not hold.
    pub fn read_bytes_from(&self, file: &File) -> io::Result<Vec<u8>> {
        Self::read_consecutive(slice::from_ref(self), file)
    }

    /// # Errors
    ///
    /// Returns the [`io::Error`] of a range that does not fit in memory or that the file does not hold.
    pub fn read_consecutive(ranges: &[Self], mut file: &File) -> io::Result<Vec<u8>> {
        ranges
            .iter()
            .try_fold(Vec::new(), |mut bytes, &Self { offset, length }| {
                let range_cut_short = io::Error::from(io::ErrorKind::UnexpectedEof);

                usize::try_from(length)
                    .map_err(io::Error::other)
                    .and_then(|byte_count| {
                        bytes
                            .try_reserve_exact(byte_count)
                            .map_err(io::Error::other)
                    })
                    .and_then(|()| file.seek(SeekFrom::Start(offset)))
                    .and_then(|_| file.take(length).read_to_end(&mut bytes))
                    .and_then(|read_byte_count| {
                        u64::try_from(read_byte_count).map_err(io::Error::other)
                    })
                    .and_then(|read_byte_count| {
                        (read_byte_count == length)
                            .then_some(bytes)
                            .ok_or(range_cut_short)
                    })
            })
    }
}
