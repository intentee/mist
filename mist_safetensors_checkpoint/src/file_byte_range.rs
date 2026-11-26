use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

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
        usize::try_from(self.length)
            .map_err(io::Error::other)
            .and_then(|length| {
                let mut bytes = vec![0; length];

                file.read_exact_at(&mut bytes, self.offset).map(|()| bytes)
            })
    }
}
