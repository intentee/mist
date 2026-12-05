use std::collections::BTreeMap;

use crate::constants::TORCH_SAVE_PICKLE_PROTOCOL;
use crate::decoded_pickle_instruction::DecodedPickleInstruction;
use crate::pickle_dict_entry::PickleDictEntry;
use crate::pickle_global::PickleGlobal;
use crate::pickle_instruction::PickleInstruction;
use crate::pickle_opcode_reader::PickleOpcodeReader;
use crate::pickle_step::PickleStep;
use crate::pickle_value::PickleValue;
use crate::torch_checkpoint_error::TorchCheckpointError;
use crate::torch_storage::TorchStorage;
use crate::torch_tensor::TorchTensor;
use crate::uncompressed_zip_archive::UncompressedZipArchive;

struct TensorLayout {
    shape: Vec<usize>,
    stride: Vec<usize>,
    storage_offset: usize,
    element_count: usize,
}

pub struct Unpickler<'archive> {
    archive: &'archive UncompressedZipArchive,
    record_directory: &'archive str,
    stack: Vec<PickleValue>,
    marks: Vec<usize>,
    memo: BTreeMap<u8, PickleValue>,
}

impl<'archive> Unpickler<'archive> {
    pub const fn new(
        archive: &'archive UncompressedZipArchive,
        record_directory: &'archive str,
    ) -> Self {
        Self {
            archive,
            record_directory,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: BTreeMap::new(),
        }
    }

    pub fn run(mut self, pickle_bytes: &[u8]) -> Result<PickleValue, TorchCheckpointError> {
        let mut reader = PickleOpcodeReader::new(pickle_bytes);

        loop {
            if let PickleStep::Stopped(value) = self.execute(reader.next_instruction()?)? {
                return match reader.remaining_byte_count() {
                    0 => Ok(value),
                    trailing_byte_count => Err(TorchCheckpointError::PickleTrailingBytes {
                        trailing_byte_count,
                    }),
                };
            }
        }
    }

    fn appended(
        &mut self,
        items: Vec<PickleValue>,
        opcode: u8,
        offset: usize,
    ) -> Result<PickleStep, TorchCheckpointError> {
        match self.top_mut(opcode, offset)? {
            PickleValue::List(list) => {
                list.extend(items);

                Ok(PickleStep::Continue)
            }
            _ => Err(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset }),
        }
    }

    fn built(&mut self, opcode: u8, offset: usize) -> Result<PickleStep, TorchCheckpointError> {
        self.pop_value(opcode, offset).and_then(|state| {
            match [self.pop_value(opcode, offset)?, state] {
                [PickleValue::OrderedDict(entries), PickleValue::Dict(state)] => {
                    Ok(self.push(PickleValue::OrderedDictWithState { entries, state }))
                }
                _ => Err(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset }),
            }
        })
    }

    fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        let mut stride = 1_usize;

        for (dimension, slot) in shape.iter().zip(strides.iter_mut()).rev() {
            *slot = stride;
            stride = stride.saturating_mul(*dimension);
        }

        strides
    }

    fn dimensions(values: Vec<PickleValue>) -> Option<Vec<usize>> {
        values
            .into_iter()
            .map(|value| match value {
                PickleValue::Int(dimension) => usize::try_from(dimension).ok(),
                _ => None,
            })
            .collect()
    }

    fn execute(
        &mut self,
        DecodedPickleInstruction {
            opcode,
            offset,
            instruction,
        }: DecodedPickleInstruction,
    ) -> Result<PickleStep, TorchCheckpointError> {
        match instruction {
            PickleInstruction::Append => self
                .pop_value(opcode, offset)
                .and_then(|item| self.appended(vec![item], opcode, offset)),
            PickleInstruction::Appends => self
                .pop_to_mark(opcode, offset)
                .and_then(|items| self.appended(items, opcode, offset)),
            PickleInstruction::BinFloat(value) => Ok(self.push(PickleValue::Float(value))),
            PickleInstruction::BinGet(memo_index) => self
                .memo
                .get(&memo_index)
                .cloned()
                .map(|value| self.push(value))
                .ok_or(TorchCheckpointError::PickleMemoEntryMissing {
                    opcode,
                    offset,
                    memo_index,
                }),
            PickleInstruction::BinInt(value) => Ok(self.push(PickleValue::Int(value))),
            PickleInstruction::BinPersId => self.pop_tuple(opcode, offset).and_then(|pid| {
                Self::storage(pid)
                    .map(|storage| self.push(PickleValue::Storage(storage)))
                    .ok_or(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset })
            }),
            PickleInstruction::BinPut(memo_index) => {
                self.top_mut(opcode, offset).cloned().map(|value| {
                    self.memo.insert(memo_index, value);

                    PickleStep::Continue
                })
            }
            PickleInstruction::BinUnicode(value) => Ok(self.push(PickleValue::String(value))),
            PickleInstruction::Build => self.built(opcode, offset),
            PickleInstruction::EmptyDict => Ok(self.push(PickleValue::Dict(Vec::new()))),
            PickleInstruction::EmptyList => Ok(self.push(PickleValue::List(Vec::new()))),
            PickleInstruction::EmptyTuple => Ok(self.push(PickleValue::Tuple(Vec::new()))),
            PickleInstruction::Global { module, name } => match [module.as_str(), name.as_str()] {
                ["collections", "OrderedDict"] => Ok(PickleGlobal::OrderedDict),
                ["torch", "FloatStorage"] => Ok(PickleGlobal::FloatStorage),
                ["torch._utils", "_rebuild_tensor_v2"] => Ok(PickleGlobal::RebuildTensorV2),
                _ => Err(TorchCheckpointError::PickleGlobalUnsupported { module, name }),
            }
            .map(|global| self.push(PickleValue::Global(global))),
            PickleInstruction::Mark => {
                self.marks.push(self.stack.len());

                Ok(PickleStep::Continue)
            }
            PickleInstruction::NewFalse => Ok(self.push(PickleValue::Bool(false))),
            PickleInstruction::NewTrue => Ok(self.push(PickleValue::Bool(true))),
            PickleInstruction::None => Ok(self.push(PickleValue::None)),
            PickleInstruction::Proto(protocol) => {
                if protocol == TORCH_SAVE_PICKLE_PROTOCOL {
                    Ok(PickleStep::Continue)
                } else {
                    Err(TorchCheckpointError::PickleProtocolUnsupported { protocol })
                }
            }
            PickleInstruction::Reduce => self.reduced(opcode, offset),
            PickleInstruction::SetItem => self.pop_value(opcode, offset).and_then(|value| {
                self.pop_value(opcode, offset).and_then(|key| {
                    self.insert_entries(vec![PickleDictEntry { key, value }], opcode, offset)
                })
            }),
            PickleInstruction::SetItems => self.set_items(opcode, offset),
            PickleInstruction::Stop => self.stopped(opcode, offset),
            PickleInstruction::Tuple => self
                .pop_to_mark(opcode, offset)
                .map(|items| self.push(PickleValue::Tuple(items))),
            PickleInstruction::Tuple1 => self
                .pop_value(opcode, offset)
                .map(|first| self.push(PickleValue::Tuple(vec![first]))),
            PickleInstruction::Tuple2 => self.pop_value(opcode, offset).and_then(|second| {
                self.pop_value(opcode, offset)
                    .map(|first| self.push(PickleValue::Tuple(vec![first, second])))
            }),
        }
    }

    fn insert_entries(
        &mut self,
        entries: Vec<PickleDictEntry<PickleValue>>,
        opcode: u8,
        offset: usize,
    ) -> Result<PickleStep, TorchCheckpointError> {
        match self.top_mut(opcode, offset)? {
            PickleValue::Dict(dict_entries) | PickleValue::OrderedDict(dict_entries) => {
                dict_entries.extend(entries);

                Ok(PickleStep::Continue)
            }
            _ => Err(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset }),
        }
    }

    fn pop_to_mark(
        &mut self,
        opcode: u8,
        offset: usize,
    ) -> Result<Vec<PickleValue>, TorchCheckpointError> {
        self.marks
            .pop()
            .map(|mark| self.stack.split_off(mark))
            .ok_or(TorchCheckpointError::PickleMarkMissing { opcode, offset })
    }

    fn pop_tuple(
        &mut self,
        opcode: u8,
        offset: usize,
    ) -> Result<Vec<PickleValue>, TorchCheckpointError> {
        match self.pop_value(opcode, offset)? {
            PickleValue::Tuple(items) => Ok(items),
            _ => Err(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset }),
        }
    }

    fn pop_value(
        &mut self,
        opcode: u8,
        offset: usize,
    ) -> Result<PickleValue, TorchCheckpointError> {
        (self.stack.len() > self.stack_floor())
            .then(|| self.stack.pop())
            .flatten()
            .ok_or(TorchCheckpointError::PickleStackUnderflow { opcode, offset })
    }

    fn push(&mut self, value: PickleValue) -> PickleStep {
        self.stack.push(value);

        PickleStep::Continue
    }

    fn rebuilt_tensor(
        &self,
        arguments: Vec<PickleValue>,
        opcode: u8,
        offset: usize,
    ) -> Result<TorchTensor, TorchCheckpointError> {
        let Ok(
            [
                PickleValue::Storage(TorchStorage { key, element_count }),
                PickleValue::Int(storage_offset),
                PickleValue::Tuple(size),
                PickleValue::Tuple(stride),
                PickleValue::Bool(_),
                PickleValue::OrderedDict(backward_hooks),
            ],
        ) = <[PickleValue; 6]>::try_from(arguments)
        else {
            return Err(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset });
        };
        let TensorLayout {
            shape,
            stride,
            storage_offset,
            element_count: tensor_element_count,
        } = Self::dimensions(size)
            .ok_or(TorchCheckpointError::TensorShapeNotDimensions { opcode, offset })
            .and_then(|shape| {
                Self::dimensions(stride)
                    .ok_or(TorchCheckpointError::TensorStrideNotDimensions { opcode, offset })
                    .and_then(|stride| {
                        usize::try_from(storage_offset)
                            .map_err(TorchCheckpointError::TensorStorageOffsetNotUsize)
                            .and_then(|storage_offset| {
                                backward_hooks.is_empty().then_some(storage_offset).ok_or(
                                    TorchCheckpointError::TensorBackwardHooksPresent {
                                        opcode,
                                        offset,
                                    },
                                )
                            })
                            .and_then(|storage_offset| {
                                shape
                                    .iter()
                                    .try_fold(1_usize, |count, dimension| {
                                        count.checked_mul(*dimension)
                                    })
                                    .ok_or(TorchCheckpointError::TensorElementCountOverflow {
                                        opcode,
                                        offset,
                                    })
                                    .map(|element_count| TensorLayout {
                                        shape: shape.clone(),
                                        stride,
                                        storage_offset,
                                        element_count,
                                    })
                            })
                    })
            })?;

        if Self::contiguous_strides(&shape) != stride {
            return Err(TorchCheckpointError::TensorNotContiguous { shape, stride });
        }

        let storage_bytes = self
            .archive
            .entry(&format!("{}/data/{key}", self.record_directory))?;

        if Some(storage_bytes.len()) != element_count.checked_mul(size_of::<f32>()) {
            return Err(TorchCheckpointError::StorageByteLengthMismatch {
                key,
                byte_length: storage_bytes.len(),
                element_count,
            });
        }

        storage_offset
            .checked_mul(size_of::<f32>())
            .and_then(|tensor_byte_start| {
                storage_offset
                    .checked_add(tensor_element_count)
                    .and_then(|tensor_end| tensor_end.checked_mul(size_of::<f32>()))
                    .and_then(|tensor_byte_end| {
                        storage_bytes.get(tensor_byte_start..tensor_byte_end)
                    })
            })
            .map(|tensor_bytes| TorchTensor {
                values: tensor_bytes
                    .as_chunks::<{ size_of::<f32>() }>()
                    .0
                    .iter()
                    .map(|element| f64::from(f32::from_le_bytes(*element)))
                    .collect(),
                shape: shape.clone(),
            })
            .ok_or(TorchCheckpointError::TensorOutsideStorage {
                key,
                shape,
                storage_offset,
                storage_element_count: element_count,
            })
    }

    fn reduced(&mut self, opcode: u8, offset: usize) -> Result<PickleStep, TorchCheckpointError> {
        self.pop_tuple(opcode, offset).and_then(|arguments| {
            match self.pop_value(opcode, offset)? {
                PickleValue::Global(PickleGlobal::OrderedDict) if arguments.is_empty() => {
                    Ok(self.push(PickleValue::OrderedDict(Vec::new())))
                }
                PickleValue::Global(PickleGlobal::RebuildTensorV2) => self
                    .rebuilt_tensor(arguments, opcode, offset)
                    .map(|tensor| self.push(PickleValue::Tensor(tensor))),
                _ => Err(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset }),
            }
        })
    }

    fn set_items(&mut self, opcode: u8, offset: usize) -> Result<PickleStep, TorchCheckpointError> {
        self.pop_to_mark(opcode, offset).and_then(|items| {
            let (pairs, unpaired) = items.as_chunks::<2>();

            if unpaired.is_empty() {
                self.insert_entries(
                    pairs
                        .iter()
                        .map(|[key, value]| PickleDictEntry {
                            key: key.clone(),
                            value: value.clone(),
                        })
                        .collect(),
                    opcode,
                    offset,
                )
            } else {
                Err(TorchCheckpointError::PickleStackValueUnexpected { opcode, offset })
            }
        })
    }

    fn stack_floor(&self) -> usize {
        self.marks.last().map_or(0, |&mark| mark)
    }

    fn stopped(&mut self, opcode: u8, offset: usize) -> Result<PickleStep, TorchCheckpointError> {
        self.pop_value(opcode, offset).and_then(|value| {
            if self.stack.is_empty() && self.marks.is_empty() {
                Ok(PickleStep::Stopped(value))
            } else {
                Err(TorchCheckpointError::PickleStackNotEmptyAtStop { offset })
            }
        })
    }

    fn storage(pid: Vec<PickleValue>) -> Option<TorchStorage> {
        <[PickleValue; 5]>::try_from(pid)
            .ok()
            .and_then(|pid_fields| match pid_fields {
                [
                    PickleValue::String(tag),
                    PickleValue::Global(PickleGlobal::FloatStorage),
                    PickleValue::String(key),
                    PickleValue::String(_),
                    PickleValue::Int(element_count),
                ] if tag == "storage" => usize::try_from(element_count)
                    .ok()
                    .map(|element_count| TorchStorage { key, element_count }),
                _ => None,
            })
    }

    fn top_mut(
        &mut self,
        opcode: u8,
        offset: usize,
    ) -> Result<&mut PickleValue, TorchCheckpointError> {
        let holds_values_above_the_mark = self.stack.len() > self.stack_floor();

        self.stack
            .last_mut()
            .filter(|_| holds_values_above_the_mark)
            .ok_or(TorchCheckpointError::PickleStackUnderflow { opcode, offset })
    }
}
