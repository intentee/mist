use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend_profile::BackendProfile;
use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_backend_reference::synthetic_reference_transformer::SyntheticReferenceTransformer;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_decoder_layout_fixtures::tiny_byte_level_decoder::tiny_byte_level_decoder;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_f64_transformer::reference_transformer::ReferenceTransformer;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
use mist_serving_capacity_plan_tests::tiny_byte_level_backend_profile::tiny_byte_level_backend_profile;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer_fixtures::tiny_byte_level_token_byte_table::tiny_byte_level_token_byte_table;
use mist_tokenizer_fixtures::tiny_token_byte_table::tiny_token_byte_table;
use mist_tokenizer_fixtures::tiny_token_byte_table_error::TinyTokenByteTableError;

use crate::greedy_generation_request::greedy_generation_request;
use crate::tiny_engine_thread_error::TinyEngineThreadError;

pub struct TinyEngineThreadParts {
    pub transformer: ReferenceTransformer,
    pub backend_profile: BackendProfile,
    pub capacity_plan: CapacityPlan,
    pub vocabulary_token_ids: AllowedTokenIdSet,
    pub engine_warmup: EngineWarmup<LlguidanceTokenConstraint>,
}

impl TinyEngineThreadParts {
    /// # Errors
    ///
    /// Returns [`TinyEngineThreadError::VocabularyNotLoadable`] when the byte-level vocabulary cannot be loaded.
    pub fn for_byte_level_transformer(
        transformer: ReferenceTransformer,
        capacity_plan: CapacityPlan,
    ) -> Result<Self, TinyEngineThreadError> {
        Self::assembled(
            tiny_byte_level_token_byte_table(),
            Ok(transformer),
            BackendProfile {
                kv_pages_per_recurrent_state: capacity_plan.kv_pages_per_recurrent_state,
                ..tiny_byte_level_backend_profile()
            },
            capacity_plan,
        )
    }

    /// # Errors
    ///
    /// Returns [`TinyEngineThreadError::ModelNotLoadable`] or [`TinyEngineThreadError::VocabularyNotLoadable`] when the tiny reference model or its vocabulary cannot be loaded.
    pub fn load() -> Result<Self, TinyEngineThreadError> {
        Self::assembled(
            tiny_token_byte_table(),
            SyntheticReferenceTransformer::load_tiny_hybrid()
                .map(|SyntheticReferenceTransformer { transformer }| transformer)
                .map_err(TinyEngineThreadError::ModelNotLoadable),
            tiny_backend_profile(),
            tiny_capacity_plan(),
        )
    }

    /// # Errors
    ///
    /// Returns [`TinyEngineThreadError::ModelNotLoadable`] or [`TinyEngineThreadError::VocabularyNotLoadable`] when the byte-level tiny reference model or its vocabulary cannot be loaded.
    pub fn load_byte_level() -> Result<Self, TinyEngineThreadError> {
        SyntheticReferenceTransformer::load(tiny_byte_level_decoder())
            .map_err(TinyEngineThreadError::ModelNotLoadable)
            .and_then(|SyntheticReferenceTransformer { transformer }| {
                Self::for_byte_level_transformer(transformer, tiny_byte_level_capacity_plan())
            })
    }

    #[must_use]
    pub fn without_backend_batch_rows(self) -> Self {
        Self {
            backend_profile: BackendProfile {
                batch_row_capacity: 0,
                ..self.backend_profile
            },
            ..self
        }
    }

    fn assembled(
        token_byte_table: Result<TokenByteTable, TinyTokenByteTableError>,
        transformer: Result<ReferenceTransformer, TinyEngineThreadError>,
        backend_profile: BackendProfile,
        capacity_plan: CapacityPlan,
    ) -> Result<Self, TinyEngineThreadError> {
        token_byte_table
            .map_err(TinyEngineThreadError::VocabularyNotLoadable)
            .and_then(|token_byte_table| {
                transformer.map(|transformer| Self {
                    transformer,
                    backend_profile,
                    capacity_plan,
                    vocabulary_token_ids: token_byte_table.vocabulary_token_ids(),
                    engine_warmup: EngineWarmup::Generation(greedy_generation_request(
                        vec![1],
                        NonZeroUsize::MIN,
                    )),
                })
            })
    }

    /// # Errors
    ///
    /// Returns the [`TinyEngineThreadError`] of a tiny engine that cannot be built.
    pub fn into_engine(
        self,
    ) -> Result<InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint>, TinyEngineThreadError>
    {
        let Self {
            transformer,
            backend_profile,
            capacity_plan,
            vocabulary_token_ids,
            ..
        } = self;

        Self::assembled_engine(
            transformer,
            backend_profile,
            &capacity_plan,
            vocabulary_token_ids,
        )
    }

    /// # Errors
    ///
    /// Returns the [`TinyEngineThreadError`] of a tiny engine that cannot be built or started.
    pub fn start(
        self,
    ) -> Result<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>, TinyEngineThreadError>
    {
        let Self {
            transformer,
            backend_profile,
            capacity_plan,
            vocabulary_token_ids,
            engine_warmup,
        } = self;

        Self::assembled_engine(
            transformer,
            backend_profile,
            &capacity_plan,
            vocabulary_token_ids,
        )
        .and_then(|engine| {
            EngineThread::start(engine, engine_warmup)
                .map_err(TinyEngineThreadError::EngineThreadNotStartable)
        })
    }

    fn assembled_engine(
        transformer: ReferenceTransformer,
        backend_profile: BackendProfile,
        capacity_plan: &CapacityPlan,
        vocabulary_token_ids: AllowedTokenIdSet,
    ) -> Result<InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint>, TinyEngineThreadError>
    {
        InferenceEnginePlan::new(capacity_plan, &backend_profile)
            .map_err(TinyEngineThreadError::EngineNotPlanned)
            .and_then(|engine_plan| {
                ReferenceBackend::new(transformer, backend_profile, Arc::new(vocabulary_token_ids))
                    .map_err(TinyEngineThreadError::BackendNotCreatable)
                    .and_then(|backend| {
                        InferenceEngine::new(backend, &engine_plan)
                            .map_err(TinyEngineThreadError::EngineNotCreatable)
                    })
            })
    }
}
