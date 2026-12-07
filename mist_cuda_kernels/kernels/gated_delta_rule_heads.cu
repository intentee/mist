#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_pipeline_primitives.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "delta_rule_chunks.cuh"
#include "delta_rule_column_parts.cuh"
#include "delta_rule_token_gate.cuh"
#include "mid_segment_snapshot_saves.cuh"
#include "kernel_arguments.cuh"

namespace {

constexpr std::uint32_t chunk_tokens = mist::tokens_per_delta_rule_chunk;
constexpr std::uint32_t part_rows = mist::delta_rule_part_rows;
constexpr std::uint32_t block_columns = mist::delta_rule_block_columns;
constexpr std::uint32_t max_key_dimension = mist::delta_rule_max_key_dimension;
constexpr std::uint32_t bf16_per_vector = mist::bf16_per_vector;
constexpr std::uint32_t bf16_per_half_vector = sizeof(uint2) / sizeof(__nv_bfloat16);
constexpr std::uint32_t floats_per_vector = mist::floats_per_vector;
/// Shared memory has 32 banks (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Memory").
constexpr std::uint32_t shared_memory_banks = 32;
/// Successive 32-bit words map to successive banks (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Memory").
constexpr std::uint32_t shared_memory_bank_bytes = 4;
constexpr std::uint32_t bf16_per_bank_row =
    shared_memory_banks * shared_memory_bank_bytes / static_cast<std::uint32_t>(sizeof(__nv_bfloat16));
constexpr std::uint32_t staged_key_row_elements = max_key_dimension + (bf16_per_vector * (max_key_dimension / bf16_per_bank_row));
constexpr std::uint32_t bf16_pairs_per_vector = bf16_per_vector / 2;
using PartRows = mist::DeltaRulePartRows;
using ColumnPart = mist::DeltaRuleColumnPart;
using StagedKeyRow = __nv_bfloat16[staged_key_row_elements];
using ChunkRowValues = float[chunk_tokens];

struct ChunkStateProjections {
    ChunkRowValues onto_keys;
    ChunkRowValues onto_queries;
};

struct ChunkSolution {
    ChunkRowValues deltas;
    ChunkRowValues outputs;
};

struct __align__(16) StagedChunk {
    StagedKeyRow keys[chunk_tokens];
    StagedKeyRow queries[chunk_tokens];
    __nv_bfloat16 values[chunk_tokens][block_columns];
    float key_coefficients[chunk_tokens][chunk_tokens];
    float query_coefficients[chunk_tokens][chunk_tokens];
    float decays_to_chunk_end[chunk_tokens];
    float decays_since_chunk_start[chunk_tokens];
    mist::DeltaRuleTokenGate gates[chunk_tokens];
};

struct ChunkStaging {
    StagedChunk chunks[2];
    __align__(16) float open_chunk_deltas[chunk_tokens][block_columns];
};

struct BlockColumns {
    std::uint32_t first_column;
    std::uint32_t column_count;
};

struct HeadTokenRows {
    const __nv_bfloat16* queries;
    const __nv_bfloat16* keys;
    std::uint32_t query_key_head;
    std::uint32_t query_key_head_count;
    std::uint32_t key_dimension;
};

struct HeadValueColumns {
    const __nv_bfloat16* values;
    std::uint64_t row_column_count;
    std::uint64_t first_column;
};

struct HeadChunkInputs {
    HeadTokenRows token_rows;
    HeadValueColumns value_columns;
    const mist::DeltaRuleTokenGate* token_gates;
    mist::DeltaRuleChunkCoefficientInputs coefficients;
    std::uint32_t value_head;
    std::uint32_t value_head_count;
};

struct HeadCache {
    float* state;
    mist::DeltaRuleOpenChunkRows open_chunk;
    const __nv_bfloat16* open_chunk_keys;
    std::uint32_t value_dimension;
};

__device__ std::uint32_t staged_key_column(const std::uint32_t column)
{
    return column + (bf16_per_vector * (column / bf16_per_bank_row));
}

__device__ void load_part_rows(const StagedKeyRow& row, const std::uint32_t part, PartRows& elements)
{
    mist::unpack_bf16_vector(mist::loaded_bf16_vector(&row[staged_key_column(part * part_rows)]), &elements[0]);
    mist::unpack_bf16_vector(mist::loaded_bf16_vector(&row[staged_key_column((part * part_rows) + bf16_per_vector)]), &elements[bf16_per_vector]);
}

__device__ void copy_bf16_elements_async(void* const destination, const void* const source, const std::uint32_t element_count)
{
    if (element_count == bf16_per_vector) {
        __pipeline_memcpy_async(destination, source, sizeof(uint4));
    } else {
        __pipeline_memcpy_async(destination, source, sizeof(uint2));
    }
}

__device__ std::uint32_t bf16_elements_per_copy(const std::uint32_t row_element_count)
{
    return row_element_count % bf16_per_vector == 0 ? bf16_per_vector : bf16_per_half_vector;
}

__device__ void stage_token_rows(
    StagedChunk& staged,
    const HeadTokenRows rows,
    const mist::DeltaRuleChunk chunk)
{
    const std::uint32_t elements_per_copy = bf16_elements_per_copy(rows.key_dimension);
    const std::uint32_t copies_per_row = rows.key_dimension / elements_per_copy;

    for (std::uint32_t copy = threadIdx.x; copy < chunk_tokens * copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = copy / copies_per_row;
        const std::uint32_t first_column = (copy % copies_per_row) * elements_per_copy;

        if (row >= chunk.first_new_row && row < chunk.row_end) {
            const std::uint64_t element =
                ((((static_cast<std::uint64_t>(chunk.first_new_token) + row - chunk.first_new_row) * rows.query_key_head_count) +
                  rows.query_key_head) *
                 rows.key_dimension) +
                first_column;

            copy_bf16_elements_async(&staged.keys[row][staged_key_column(first_column)], &rows.keys[element], elements_per_copy);
            copy_bf16_elements_async(&staged.queries[row][staged_key_column(first_column)], &rows.queries[element], elements_per_copy);
        }
    }
}

__device__ void zero_unstaged_token_rows(StagedChunk& staged, const mist::DeltaRuleChunk chunk)
{
    constexpr std::uint32_t vectors_per_row = staged_key_row_elements / bf16_per_vector;
    const uint4 zero = make_uint4(0U, 0U, 0U, 0U);

    for (std::uint32_t vector = threadIdx.x; vector < chunk_tokens * vectors_per_row; vector += blockDim.x) {
        const std::uint32_t row = vector / vectors_per_row;
        const std::size_t first_element = static_cast<std::size_t>(vector % vectors_per_row) * bf16_per_vector;

        if (row < chunk.first_new_row || row >= chunk.row_end) {
            std::memcpy(__builtin_assume_aligned(&staged.queries[row][first_element], sizeof(uint4)), &zero, sizeof(uint4));

            if (row >= chunk.row_end || !mist::delta_rule_chunk_completes(chunk)) {
                std::memcpy(__builtin_assume_aligned(&staged.keys[row][first_element], sizeof(uint4)), &zero, sizeof(uint4));
            }
        }
    }
}

__device__ void stage_value_columns(
    StagedChunk& staged,
    const HeadValueColumns columns,
    const mist::DeltaRuleChunk chunk,
    const BlockColumns block)
{
    const std::uint32_t elements_per_copy = bf16_elements_per_copy(block.column_count);
    const std::uint32_t copies_per_row = block.column_count / elements_per_copy;

    for (std::uint32_t copy = threadIdx.x; copy < chunk_tokens * copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = copy / copies_per_row;
        const std::uint32_t first_column = (copy % copies_per_row) * elements_per_copy;

        if (row >= chunk.first_new_row && row < chunk.row_end) {
            const std::uint64_t token = chunk.first_new_token + row - chunk.first_new_row;

            copy_bf16_elements_async(
                &staged.values[row][first_column],
                &columns.values[(token * columns.row_column_count) + columns.first_column + block.first_column + first_column],
                elements_per_copy);
        }
    }
}

__device__ void stage_chunk_coefficients(StagedChunk& staged, const HeadChunkInputs& inputs, const mist::DeltaRuleChunk chunk)
{
    constexpr std::uint32_t vectors_per_row = chunk_tokens / floats_per_vector;

    for (std::uint32_t vector = threadIdx.x; vector < chunk_tokens * vectors_per_row; vector += blockDim.x) {
        const std::uint32_t row = vector / vectors_per_row;
        const std::uint32_t first_coefficient = (vector % vectors_per_row) * floats_per_vector;

        if (row >= chunk.first_new_row && row < chunk.row_end) {
            const std::uint64_t token_value_head =
                ((chunk.first_new_token + static_cast<std::uint64_t>(row) - chunk.first_new_row) * inputs.value_head_count) +
                inputs.value_head;

            __pipeline_memcpy_async(
                &staged.key_coefficients[row][first_coefficient],
                &inputs.coefficients.key_coefficients[(token_value_head * chunk_tokens) + first_coefficient],
                sizeof(float4));
            __pipeline_memcpy_async(
                &staged.query_coefficients[row][first_coefficient],
                &inputs.coefficients.query_coefficients[(token_value_head * chunk_tokens) + first_coefficient],
                sizeof(float4));

            if (row == chunk_tokens - 1) {
                __pipeline_memcpy_async(
                    &staged.decays_to_chunk_end[first_coefficient],
                    &inputs.coefficients.decays_to_chunk_end[(token_value_head * chunk_tokens) + first_coefficient],
                    sizeof(float4));
            }

            if (first_coefficient == 0) {
                __pipeline_memcpy_async(
                    &staged.decays_since_chunk_start[row],
                    &inputs.coefficients.decays_since_chunk_start[token_value_head],
                    sizeof(float));
                __pipeline_memcpy_async(&staged.gates[row], &inputs.token_gates[token_value_head], sizeof(mist::DeltaRuleTokenGate));
            }
        }
    }
}

__device__ void stage_open_chunk_rows(
    ChunkStaging& staging,
    StagedChunk& staged,
    const HeadCache& cache,
    const mist::DeltaRuleChunk chunk,
    const BlockColumns block,
    const std::uint32_t key_dimension)
{
    const std::uint32_t delta_copies_per_row = block.column_count / floats_per_vector;
    const std::uint32_t key_elements_per_copy = bf16_elements_per_copy(key_dimension);
    const std::uint32_t key_copies_per_row = key_dimension / key_elements_per_copy;

    for (std::uint32_t copy = threadIdx.x; copy < chunk.first_new_row * delta_copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = copy / delta_copies_per_row;
        const std::uint32_t first_column = (copy % delta_copies_per_row) * floats_per_vector;

        __pipeline_memcpy_async(
            &staging.open_chunk_deltas[row][first_column],
            &cache.open_chunk.deltas[(static_cast<std::uint64_t>(row) * cache.value_dimension) + block.first_column + first_column],
            sizeof(float4));
    }

    if (!mist::delta_rule_chunk_completes(chunk)) {
        return;
    }

    for (std::uint32_t copy = threadIdx.x; copy < chunk.first_new_row * key_copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = copy / key_copies_per_row;
        const std::uint32_t first_column = (copy % key_copies_per_row) * key_elements_per_copy;

        copy_bf16_elements_async(
            &staged.keys[row][staged_key_column(first_column)],
            &cache.open_chunk_keys[(static_cast<std::uint64_t>(row) * key_dimension) + first_column],
            key_elements_per_copy);
    }
}

struct PackedPartRows {
    uint4 vectors[part_rows / bf16_per_vector];
};

__device__ PackedPartRows loaded_packed_part_rows(const StagedKeyRow& row, const std::uint32_t part)
{
    PackedPartRows packed {};

#pragma unroll
    for (std::uint32_t vector = 0; vector < part_rows / bf16_per_vector; ++vector) {
        packed.vectors[vector] = mist::loaded_bf16_vector(&row[staged_key_column((part * part_rows) + (vector * bf16_per_vector))]);
    }

    return packed;
}

__device__ mist::DeltaRulePartRowPair part_row_pair_of(const PackedPartRows& packed, const std::uint32_t pair)
{
    const uint4 vector = packed.vectors[pair / bf16_pairs_per_vector];
    const unsigned int pairs[bf16_pairs_per_vector] = {vector.x, vector.y, vector.z, vector.w};

    return mist::unpacked_bf16_pair(pairs[pair % bf16_pairs_per_vector]);
}

__device__ void project_state_onto_staged_rows(
    const StagedKeyRow (&rows)[chunk_tokens],
    const PartRows& state,
    const ColumnPart column_part,
    ChunkRowValues& projections)
{
    PackedPartRows packed[chunk_tokens];

#pragma unroll
    for (std::uint32_t row = 0; row < chunk_tokens; ++row) {
        packed[row] = loaded_packed_part_rows(rows[row], column_part.part);
    }

    mist::project_delta_rule_part_state(
        state,
        [&](const std::uint32_t projection, const std::uint32_t pair) { return part_row_pair_of(packed[projection], pair); },
        projections);
    mist::sum_delta_rule_column_parts_of_projections(projections, column_part);
}

__device__ void project_state_onto_chunk_rows(
    const StagedChunk& staged,
    const PartRows& state,
    const ColumnPart column_part,
    ChunkStateProjections& projections)
{
    project_state_onto_staged_rows(staged.keys, state, column_part, projections.onto_keys);
    project_state_onto_staged_rows(staged.queries, state, column_part, projections.onto_queries);
}

template <bool WholeChunk>
__device__ void solve_chunk_deltas_and_outputs(
    const ChunkStaging& staging,
    const StagedChunk& staged,
    const ChunkStateProjections& projections,
    const mist::DeltaRuleChunk chunk,
    const ColumnPart column_part,
    ChunkSolution& solution)
{
#pragma unroll
    for (std::uint32_t row = 0; row < chunk_tokens; ++row) {
        if (!WholeChunk && row < chunk.first_new_row) {
            solution.deltas[row] = staging.open_chunk_deltas[row][column_part.block_column];
        } else if (WholeChunk || row < chunk.row_end) {
            const float decay = staged.decays_since_chunk_start[row];
            float delta = mist::delta_rule_scaled_value_residual(
                staged.gates[row].beta,
                __bfloat162float(staged.values[row][column_part.block_column]),
                decay,
                projections.onto_keys[row]);

#pragma unroll
            for (std::uint32_t earlier_row = 0; earlier_row < row; ++earlier_row) {
                delta = mist::delta_rule_forward_substitution_step(delta, staged.key_coefficients[row][earlier_row], solution.deltas[earlier_row]);
            }

            solution.deltas[row] = delta;

            float output = mist::delta_rule_output_of_chunk_start_state(decay, projections.onto_queries[row]);

#pragma unroll
            for (std::uint32_t earlier_row = 0; earlier_row <= row; ++earlier_row) {
                output = mist::delta_rule_output_with_chunk_row_term(output, staged.query_coefficients[row][earlier_row], solution.deltas[earlier_row]);
            }

            solution.outputs[row] = output;
        }
    }
}

__device__ void advance_state_past_chunk(
    const StagedChunk& staged,
    const ChunkRowValues& deltas,
    const ColumnPart column_part,
    PartRows& state)
{
    mist::decay_delta_rule_state(state, staged.decays_since_chunk_start[chunk_tokens - 1]);

#pragma unroll
    for (std::uint32_t row = 0; row < chunk_tokens; ++row) {
        PartRows keys;

        load_part_rows(staged.keys[row], column_part.part, keys);
        mist::add_chunk_row_to_delta_rule_state(state, keys, staged.decays_to_chunk_end[row], deltas[row]);
    }
}

template <bool WholeChunk>
__device__ void store_chunk_outputs_and_deltas(
    const ChunkSolution& solution,
    const HeadCache& cache,
    const mist::DeltaRuleChunk chunk,
    const ColumnPart column_part,
    __nv_bfloat16* const output_rows,
    const HeadChunkInputs& inputs)
{
    if (column_part.part != 0) {
        return;
    }

#pragma unroll
    for (std::uint32_t row = 0; row < chunk_tokens; ++row) {
        if (WholeChunk || (row >= chunk.first_new_row && row < chunk.row_end)) {
            const std::uint64_t token = chunk.first_new_token + row - chunk.first_new_row;

            output_rows[(((token * inputs.value_head_count) + inputs.value_head) * cache.value_dimension) + column_part.column] =
                __float2bfloat16_rn(solution.outputs[row]);

            if (!WholeChunk && !mist::delta_rule_chunk_completes(chunk)) {
                cache.open_chunk.deltas[(static_cast<std::uint64_t>(row) * cache.value_dimension) + column_part.column] =
                    solution.deltas[row];
            }
        }
    }
}

__device__ void zero_staged_key_padding(ChunkStaging& staging, const std::uint32_t key_dimension)
{
    const std::uint32_t padded_row_elements = ((key_dimension + part_rows - 1) / part_rows) * part_rows;
    const std::uint32_t padding_elements = padded_row_elements - key_dimension;

    for (std::uint32_t element = threadIdx.x; element < 2 * chunk_tokens * padding_elements; element += blockDim.x) {
        const std::uint32_t row = element / padding_elements;
        const std::uint32_t column = key_dimension + (element % padding_elements);

        for (StagedChunk& staged : staging.chunks) {
            if (row < chunk_tokens) {
                staged.keys[row][staged_key_column(column)] = __float2bfloat16_rn(0.0F);
            } else {
                staged.queries[row - chunk_tokens][staged_key_column(column)] = __float2bfloat16_rn(0.0F);
            }
        }
    }
}

__device__ void stage_chunk(
    ChunkStaging& staging,
    StagedChunk& staged,
    const HeadChunkInputs& inputs,
    const HeadCache& cache,
    const mist::DeltaRuleChunk chunk,
    const BlockColumns block)
{
    stage_token_rows(staged, inputs.token_rows, chunk);
    stage_value_columns(staged, inputs.value_columns, chunk, block);
    stage_chunk_coefficients(staged, inputs, chunk);

    if (chunk.first_new_row != 0) {
        stage_open_chunk_rows(staging, staged, cache, chunk, block, inputs.token_rows.key_dimension);
    }

    if (chunk.first_new_row != 0 || !mist::delta_rule_chunk_completes(chunk)) {
        zero_unstaged_token_rows(staged, chunk);
    }
}

}

extern "C" __global__ void __launch_bounds__(mist::delta_rule_max_threads_per_block) gated_delta_rule_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::Values<const __nv_bfloat16> values,
    const mist::ValueTokenRowColumnCount value_token_row_column_count,
    const mist::FirstValueColumn first_value_column,
    const mist::DeltaRuleTokenGate* const token_gates,
    const mist::KeyCoefficients<const float> key_coefficients,
    const mist::QueryCoefficients<const float> query_coefficients,
    const mist::DecaysToChunkEnd<const float> decays_to_chunk_end,
    const mist::DecaysSinceChunkStart<const float> decays_since_chunk_start,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::TokenCount token_count,
    const mist::SequenceSlotCount sequence_slot_count,
    const mist::QueryKeyHeadCount query_key_head_count,
    const mist::KeyDimension key_dimension,
    const mist::ValueDimension value_dimension,
    const mist::RecurrentStateFragments<float* const> value_head_fragments,
    const mist::RecurrentStateFragments<__nv_bfloat16* const> open_chunk_key_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstRecurrentStateFragment first_value_head_fragment,
    const mist::FirstOpenChunkRowsFragment first_open_chunk_rows_fragment,
    const mist::FirstOpenChunkKeysFragment first_open_chunk_keys_fragment,
    const mist::MidSegmentSnapshotSaves mid_segment_snapshot_saves,
    __nv_bfloat16* const outputs)
{
    cudaGridDependencySynchronize();

    __shared__ ChunkStaging staging;

    const mist::DeltaRuleSequence sequence = mist::delta_rule_sequence(
        sequence_token_starts,
        sequence_token_counts,
        sequence_slots,
        token_positions,
        token_count,
        sequence_slot_count,
        blockIdx.x);
    const std::uint32_t parts_per_column = (key_dimension.value + part_rows - 1) / part_rows;
    const std::uint32_t block_column_count = blockDim.x / parts_per_column;
    const std::uint32_t column_block_count = value_dimension.value / block_column_count;
    const std::uint32_t value_head_count = gridDim.y / column_block_count;
    const std::uint32_t value_head = blockIdx.y / column_block_count;
    const BlockColumns block {(blockIdx.y % column_block_count) * block_column_count, block_column_count};
    const ColumnPart column_part {
        threadIdx.x / parts_per_column,
        block.first_column + (threadIdx.x / parts_per_column),
        threadIdx.x % parts_per_column,
        parts_per_column};
    const std::uint32_t query_key_head = value_head / (value_head_count / query_key_head_count.value);
    const std::uint64_t sequence_fragments =
        static_cast<std::uint64_t>(sequence.sequence_slot) * fragments_per_sequence_slot.value;
    const HeadChunkInputs inputs {
        HeadTokenRows {queries.elements, keys.elements, query_key_head, query_key_head_count.value, key_dimension.value},
        HeadValueColumns {
            values.elements,
            value_token_row_column_count.value,
            first_value_column.value + (static_cast<std::uint64_t>(value_head) * value_dimension.value)},
        token_gates,
        mist::DeltaRuleChunkCoefficientInputs {
            key_coefficients.elements, query_coefficients.elements, decays_to_chunk_end.elements, decays_since_chunk_start.elements},
        value_head,
        value_head_count,
    };
    const HeadCache cache {
        value_head_fragments.elements[sequence_fragments + first_value_head_fragment.value + value_head],
        mist::delta_rule_open_chunk_rows(
            value_head_fragments.elements[sequence_fragments + first_open_chunk_rows_fragment.value + value_head],
            value_dimension),
        open_chunk_key_fragments.elements[sequence_fragments + first_open_chunk_keys_fragment.value + query_key_head],
        value_dimension.value,
    };
    float* const column_state = &cache.state[static_cast<std::uint64_t>(column_part.column) * key_dimension.value];
    const std::uint32_t chunk_count = mist::delta_rule_chunk_count(sequence);
    const mist::MidSegmentSnapshotIndexRange snapshot_range = mist::mid_segment_snapshot_range_of(mid_segment_snapshot_saves, blockIdx.x);
    PartRows state;
    bool state_advanced = false;

    if (key_dimension.value % part_rows != 0) {
        zero_staged_key_padding(staging, key_dimension.value);
    }

    mist::load_delta_rule_part_state(column_state, column_part, key_dimension.value, state);
    stage_chunk(staging, staging.chunks[0], inputs, cache, mist::delta_rule_chunk(sequence, 0), block);
    __pipeline_commit();

    std::uint32_t chunk_ordinal = 0;

    for (std::uint32_t pass_snapshot = snapshot_range.first; pass_snapshot <= snapshot_range.end; ++pass_snapshot) {
        const bool pass_ends_at_snapshot = pass_snapshot < snapshot_range.end;
        const std::uint32_t pass_chunk_end = pass_ends_at_snapshot
            ? mist::delta_rule_chunks_completed_by(sequence, mid_segment_snapshot_saves.snapshot_token_counts_in_segment[pass_snapshot])
            : chunk_count;

        if (pass_chunk_end < chunk_ordinal) {
            __trap();
        }

        for (; chunk_ordinal < pass_chunk_end; ++chunk_ordinal) {
            const mist::DeltaRuleChunk chunk = mist::delta_rule_chunk(sequence, chunk_ordinal);
            const StagedChunk& staged = staging.chunks[chunk_ordinal % 2];
            ChunkStateProjections projections {};
            ChunkSolution solution {};

            if (chunk_ordinal + 1 < chunk_count) {
                stage_chunk(
                    staging,
                    staging.chunks[(chunk_ordinal + 1) % 2],
                    inputs,
                    cache,
                    mist::delta_rule_chunk(sequence, chunk_ordinal + 1),
                    block);
            }

            __pipeline_commit();
            __pipeline_wait_prior(1);
            __syncthreads();

            if (chunk.first_new_row == 0 && mist::delta_rule_chunk_completes(chunk)) {
                project_state_onto_chunk_rows(staged, state, column_part, projections);
                solve_chunk_deltas_and_outputs<true>(
                    staging, staged, projections, chunk, column_part, solution);
                store_chunk_outputs_and_deltas<true>(solution, cache, chunk, column_part, outputs, inputs);
            } else {
                project_state_onto_chunk_rows(staged, state, column_part, projections);
                solve_chunk_deltas_and_outputs<false>(
                    staging, staged, projections, chunk, column_part, solution);
                store_chunk_outputs_and_deltas<false>(solution, cache, chunk, column_part, outputs, inputs);
            }

            if (mist::delta_rule_chunk_completes(chunk)) {
                advance_state_past_chunk(staged, solution.deltas, column_part, state);
                state_advanced = true;
            }

            __syncthreads();
        }

        if (pass_ends_at_snapshot) {
            float* const snapshot_state = mist::mid_segment_snapshot_fragment_destination(
                mid_segment_snapshot_saves, pass_snapshot, fragments_per_sequence_slot.value, first_value_head_fragment.value + value_head);

            mist::store_delta_rule_part_state(
                state, column_part, key_dimension.value, &snapshot_state[static_cast<std::uint64_t>(column_part.column) * key_dimension.value]);
        }
    }

    if (state_advanced) {
        mist::store_delta_rule_part_state(state, column_part, key_dimension.value, column_state);
    }
}
