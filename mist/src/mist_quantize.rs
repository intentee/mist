use std::io;
use std::io::Write;
use std::path;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;

use futures_util::future;
use tokio::runtime::Builder;
use tokio::runtime::Runtime;
use tokio::signal::unix;
use tokio::signal::unix::Signal;
use tokio::signal::unix::SignalKind;
use tokio::sync::Notify;

use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer::CudaCheckpointQuantizer;
use mist_cuda_checkpoint_quantizer::quantizable_model::QuantizableModel;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_supported_models::supported_models::SupportedModels;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::mist_command_error::MistCommandError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MistQuantize<'command> {
    pub served_model_id: &'command str,
    pub checkpoint_directory: &'command Path,
}

impl MistQuantize<'_> {
    /// # Errors
    ///
    /// Returns the [`MistCommandError`] of a model that is not supported or not quantizable, of sources that are not cached, of a tokenizer that cannot be opened, of a checkpoint directory that cannot be made absolute, of interrupts that cannot be observed, of a quantization that cannot be announced, or of a quantization that fails or is interrupted.
    pub fn run(&self) -> Result<(), MistCommandError> {
        let supported_models = SupportedModels::default();

        supported_models
            .model(self.served_model_id)
            .map_err(|source| MistCommandError::ModelLookup { source })
            .and_then(|supported_model| {
                QuantizableModel::of(supported_model)
                    .map_err(|source| MistCommandError::ModelNotQuantizable(Box::new(source)))
            })
            .and_then(|model| {
                CheckpointFilePaths::cached(&model.checkpoint().pins_to_download())
                    .map_err(MistCommandError::QuantizationSourcesNotCached)
                    .and_then(|source_files| {
                        source_files
                            .single_path_for_role(CheckpointFileRole::Tokenizer)
                            .map_err(MistCommandError::QuantizationTokenizerNotLocated)
                            .and_then(|tokenizer_path| {
                                OpenedTokenizer::open(&tokenizer_path)
                                    .map_err(MistCommandError::QuantizationTokenizerNotOpened)
                            })
                            .and_then(
                                |OpenedTokenizer {
                                     model_tokenizer, ..
                                 }| {
                                    self.quantized_until_interrupted(
                                        &model,
                                        &source_files,
                                        &model_tokenizer,
                                    )
                                },
                            )
                    })
            })
    }

    fn quantized_beside_interrupt_watcher(
        runtime: &Runtime,
        interrupts: Signal,
        model: &QuantizableModel<'_>,
        source_files: &CheckpointFilePaths,
        tokenizer: &ModelTokenizer,
        checkpoint_directory: &Path,
    ) -> Result<(), MistCommandError> {
        let interrupted = AtomicBool::new(false);
        let quantization_ended = Notify::new();

        thread::scope(|scope| {
            scope.spawn(|| {
                runtime.block_on(Self::watch_for_interrupt(
                    interrupts,
                    &interrupted,
                    &quantization_ended,
                ));
            });

            let quantized = CudaCheckpointQuantizer {
                model,
                source_files,
                tokenizer,
                interrupted: &interrupted,
            }
            .quantize(checkpoint_directory)
            .map(drop)
            .map_err(|source| MistCommandError::QuantizationFailed(Box::new(source)));

            quantization_ended.notify_one();

            quantized
        })
    }

    fn quantized_until_interrupted(
        &self,
        model: &QuantizableModel<'_>,
        source_files: &CheckpointFilePaths,
        tokenizer: &ModelTokenizer,
    ) -> Result<(), MistCommandError> {
        path::absolute(self.checkpoint_directory)
            .map_err(MistCommandError::CheckpointDirectoryNotMadeAbsolute)
            .and_then(|checkpoint_directory| {
                Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(MistCommandError::QuantizationRuntimeNotBuildable)
                    .and_then(|runtime| {
                        let interrupts = {
                            let _runtime_context = runtime.enter();

                            unix::signal(SignalKind::interrupt())
                        };

                        interrupts
                            .map_err(MistCommandError::QuantizationInterruptHandlerNotInstalled)
                            .and_then(|interrupts| {
                                writeln!(io::stdout(), "mist quantizes {}", self.served_model_id)
                                    .map_err(MistCommandError::QuantizationNotAnnounced)
                                    .and_then(|()| {
                                        Self::quantized_beside_interrupt_watcher(
                                            &runtime,
                                            interrupts,
                                            model,
                                            source_files,
                                            tokenizer,
                                            &checkpoint_directory,
                                        )
                                    })
                            })
                    })
            })
    }

    async fn watch_for_interrupt(
        mut interrupts: Signal,
        interrupted: &AtomicBool,
        quantization_ended: &Notify,
    ) {
        if let future::Either::Left(_) = future::select(
            Box::pin(interrupts.recv()),
            Box::pin(quantization_ended.notified()),
        )
        .await
        {
            interrupted.store(true, Ordering::Relaxed);
        }
    }
}
