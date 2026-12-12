use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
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
    pub fn read_consecutive(ranges: &[Self], file: &File) -> io::Result<Vec<u8>> {
        ranges
            .iter()
            .try_fold(Vec::new(), |mut bytes, &Self { offset, length }| {
                usize::try_from(length)
                    .map_err(io::Error::other)
                    .and_then(|byte_count| {
                        let start = bytes.len();

                        bytes
                            .try_reserve_exact(byte_count)
                            .map_err(io::Error::other)
                            .and_then(|()| {
                                bytes.resize(start.saturating_add(byte_count), 0);

                                let destination = bytes.get_mut(start..).unwrap_or(&mut []);

                                file.read_exact_at(destination, offset).map(|()| bytes)
                            })
                    })
            })
    }
}
