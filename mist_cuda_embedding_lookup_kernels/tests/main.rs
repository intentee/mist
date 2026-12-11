#![cfg(feature = "cuda")]

mod gathered_rows_are_the_embedding_rows_of_the_token_ids;
mod gathered_rows_buffer_too_small_is_rejected;
mod token_id_past_the_embedding_rows_fails_the_kernel;
