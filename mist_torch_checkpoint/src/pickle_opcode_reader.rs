use crate::decoded_pickle_instruction::DecodedPickleInstruction;
use crate::pickle_instruction::PickleInstruction;
use crate::torch_checkpoint_error::TorchCheckpointError;

pub struct PickleOpcodeReader<'pickle> {
    bytes: &'pickle [u8],
    position: usize,
}

impl<'pickle> PickleOpcodeReader<'pickle> {
    pub const fn new(bytes: &'pickle [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// Reads the argument of each opcode at the width `pickletools` of `CPython` gives it: `BINFLOAT` 8 bytes big-endian, `BININT` 4, `BININT1` 1, `BININT2` 2, and `BINUNICODE` a 4-byte length.
    pub fn next_instruction(&mut self) -> Result<DecodedPickleInstruction, TorchCheckpointError> {
        let offset = self.position;
        let [opcode] = self.take::<1>(offset)?;

        match opcode {
            b'(' => Ok(PickleInstruction::Mark),
            b')' => Ok(PickleInstruction::EmptyTuple),
            b'.' => Ok(PickleInstruction::Stop),
            b'G' => self
                .take::<8>(offset)
                .map(|bytes| PickleInstruction::BinFloat(f64::from_be_bytes(bytes))),
            b'J' => self
                .take::<4>(offset)
                .map(|bytes| PickleInstruction::BinInt(i64::from(i32::from_le_bytes(bytes)))),
            b'K' => self
                .take::<1>(offset)
                .map(|[value]| PickleInstruction::BinInt(i64::from(value))),
            b'M' => self
                .take::<2>(offset)
                .map(|bytes| PickleInstruction::BinInt(i64::from(u16::from_le_bytes(bytes)))),
            b'N' => Ok(PickleInstruction::None),
            b'Q' => Ok(PickleInstruction::BinPersId),
            b'R' => Ok(PickleInstruction::Reduce),
            b'X' => self
                .take::<4>(offset)
                .and_then(|length| self.take_string(u32::from_le_bytes(length) as usize, offset))
                .map(PickleInstruction::BinUnicode),
            b']' => Ok(PickleInstruction::EmptyList),
            b'a' => Ok(PickleInstruction::Append),
            b'b' => Ok(PickleInstruction::Build),
            b'c' => self.take_line(offset).and_then(|module| {
                self.take_line(offset)
                    .map(|name| PickleInstruction::Global { module, name })
            }),
            b'e' => Ok(PickleInstruction::Appends),
            b'h' => self
                .take::<1>(offset)
                .map(|[memo_index]| PickleInstruction::BinGet(memo_index)),
            b'q' => self
                .take::<1>(offset)
                .map(|[memo_index]| PickleInstruction::BinPut(memo_index)),
            b's' => Ok(PickleInstruction::SetItem),
            b't' => Ok(PickleInstruction::Tuple),
            b'u' => Ok(PickleInstruction::SetItems),
            b'}' => Ok(PickleInstruction::EmptyDict),
            0x80 => self
                .take::<1>(offset)
                .map(|[protocol]| PickleInstruction::Proto(protocol)),
            0x85 => Ok(PickleInstruction::Tuple1),
            0x86 => Ok(PickleInstruction::Tuple2),
            0x88 => Ok(PickleInstruction::NewTrue),
            0x89 => Ok(PickleInstruction::NewFalse),
            _ => Err(TorchCheckpointError::PickleOpcodeUnsupported { opcode, offset }),
        }
        .map(|instruction| DecodedPickleInstruction {
            opcode,
            offset,
            instruction,
        })
    }

    pub const fn remaining_byte_count(&self) -> usize {
        self.bytes.len().saturating_sub(self.position)
    }

    fn take<const LENGTH: usize>(
        &mut self,
        offset: usize,
    ) -> Result<[u8; LENGTH], TorchCheckpointError> {
        self.bytes
            .get(self.position..)
            .and_then(<[u8]>::first_chunk::<LENGTH>)
            .copied()
            .inspect(|_| {
                self.position = self.position.saturating_add(LENGTH);
            })
            .ok_or(TorchCheckpointError::PickleTruncated { offset })
    }

    fn take_line(&mut self, offset: usize) -> Result<String, TorchCheckpointError> {
        self.bytes
            .get(self.position..)
            .and_then(|rest| rest.iter().position(|byte| *byte == b'\n'))
            .ok_or(TorchCheckpointError::PickleTruncated { offset })
            .and_then(|line_length| {
                self.take_string(line_length, offset).inspect(|_| {
                    self.position = self.position.saturating_add(1);
                })
            })
    }

    fn take_slice(
        &mut self,
        length: usize,
        offset: usize,
    ) -> Result<&'pickle [u8], TorchCheckpointError> {
        let end = self.position.saturating_add(length);

        self.bytes
            .get(self.position..end)
            .inspect(|_| {
                self.position = end;
            })
            .ok_or(TorchCheckpointError::PickleTruncated { offset })
    }

    fn take_string(
        &mut self,
        length: usize,
        offset: usize,
    ) -> Result<String, TorchCheckpointError> {
        self.take_slice(length, offset).and_then(|bytes| {
            String::from_utf8(bytes.to_vec())
                .map_err(|source| TorchCheckpointError::PickleStringNotUtf8 { offset, source })
        })
    }
}
