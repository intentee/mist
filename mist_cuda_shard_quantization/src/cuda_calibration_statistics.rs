use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_forward_pass_builder::cuda_calibration_statistic_regions::CudaCalibrationStatisticRegions;
use mist_cuda_forward_pass_builder::cuda_projection_input_statistic_regions::CudaProjectionInputStatisticRegions;

use crate::calibration_statistic_widths::CalibrationStatisticWidths;
use crate::cuda_shard_quantization_error::CudaShardQuantizationError;

struct StatisticsByteCounts {
    byte_counts: [usize; 10],
    arena_byte_count: usize,
}

#[derive(Debug)]
pub struct CudaCalibrationStatistics {
    pub arena: CudaDeviceAllocation,
    pub regions: CudaCalibrationStatisticRegions,
}

impl CudaCalibrationStatistics {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationError`] of statistics whose bytes overflow or that the device cannot allocate.
    pub fn reserved(
        device: &CudaDevice,
        widths: CalibrationStatisticWidths,
    ) -> Result<Self, CudaShardQuantizationError> {
        let gram_byte_count = |width: NonZeroU32| {
            checked_region_byte_count(&[width.get(), width.get()], size_of::<f64>())
        };
        let maximum_byte_count = size_of::<f32>();

        gram_byte_count(widths.hidden)
            .and_then(|hidden| {
                gram_byte_count(widths.token_mixer_output_projection_input).and_then(
                    |token_mixer_output_projection_input| {
                        gram_byte_count(widths.down_projection_input).map(|down_projection_input| {
                            [
                                hidden,
                                token_mixer_output_projection_input,
                                hidden,
                                down_projection_input,
                                maximum_byte_count,
                                maximum_byte_count,
                                maximum_byte_count,
                                maximum_byte_count,
                                maximum_byte_count,
                                maximum_byte_count,
                            ]
                        })
                    },
                )
            })
            .and_then(|byte_counts| {
                byte_counts
                    .iter()
                    .try_fold(0_usize, |total, &byte_count| total.checked_add(byte_count))
                    .map(|arena_byte_count| StatisticsByteCounts {
                        byte_counts,
                        arena_byte_count,
                    })
            })
            .ok_or(CudaShardQuantizationError::StatisticsByteCountOverflow { widths })
            .and_then(
                |StatisticsByteCounts {
                     byte_counts,
                     arena_byte_count,
                 }| {
                    device
                        .allocate_memory(arena_byte_count)
                        .map_err(CudaShardQuantizationError::StatisticsNotAllocated)
                        .and_then(|arena| {
                            arena
                                .consecutive_sub_regions(byte_counts)
                                .map_err(CudaShardQuantizationError::StatisticsArenaNotCarved)
                                .map(
                                    |[
                                        token_mixer_input_gram,
                                        output_projection_input_gram,
                                        mlp_input_gram,
                                        down_projection_input_gram,
                                        token_mixer_input_maximum,
                                        output_projection_input_maximum,
                                        mlp_input_maximum,
                                        down_projection_input_maximum,
                                        key_absolute_maximum,
                                        value_absolute_maximum,
                                    ]| Self {
                                        regions: CudaCalibrationStatisticRegions {
                                            token_mixer_input:
                                                CudaProjectionInputStatisticRegions {
                                                    gram: token_mixer_input_gram,
                                                    absolute_maximum: token_mixer_input_maximum,
                                                },
                                            token_mixer_output_projection_input:
                                                CudaProjectionInputStatisticRegions {
                                                    gram: output_projection_input_gram,
                                                    absolute_maximum:
                                                        output_projection_input_maximum,
                                                },
                                            gate_and_up_projection_input:
                                                CudaProjectionInputStatisticRegions {
                                                    gram: mlp_input_gram,
                                                    absolute_maximum: mlp_input_maximum,
                                                },
                                            down_projection_input:
                                                CudaProjectionInputStatisticRegions {
                                                    gram: down_projection_input_gram,
                                                    absolute_maximum: down_projection_input_maximum,
                                                },
                                            key_absolute_maximum,
                                            value_absolute_maximum,
                                        },
                                        arena,
                                    },
                                )
                        })
                },
            )
    }

    /// # Errors
    ///
    /// Returns [`CudaShardQuantizationError::StatisticsNotRead`] when the device cannot read the maximum.
    pub fn downloaded_maximum(
        device: &CudaDevice,
        maximum: &CudaDeviceRegion,
    ) -> Result<f32, CudaShardQuantizationError> {
        let mut bytes = [0_u8; size_of::<f32>()];

        device
            .copy_from_device(maximum, 0, &mut bytes)
            .map_err(CudaShardQuantizationError::StatisticsNotRead)
            .map(|()| f32::from_le_bytes(bytes))
    }

    /// # Errors
    ///
    /// Returns [`CudaShardQuantizationError::StatisticsNotFreed`] when the device does not free the statistics.
    pub fn released(self, device: &CudaDevice) -> Result<(), CudaShardQuantizationError> {
        device
            .free_memory(self.arena)
            .map_err(CudaShardQuantizationError::StatisticsNotFreed)
    }

    /// # Errors
    ///
    /// Returns [`CudaShardQuantizationError::StatisticsNotZeroed`] when the device cannot zero the statistics.
    pub fn zero(&self, device: &CudaDevice) -> Result<(), CudaShardQuantizationError> {
        device
            .zero_memory(&self.arena)
            .map_err(CudaShardQuantizationError::StatisticsNotZeroed)
    }
}
