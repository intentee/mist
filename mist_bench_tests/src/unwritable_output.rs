use std::io;
use std::io::ErrorKind;
use std::io::Write;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnwritableOutput;

impl Write for UnwritableOutput {
    fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
        Err(io::Error::from(ErrorKind::BrokenPipe))
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::from(ErrorKind::BrokenPipe))
    }
}
