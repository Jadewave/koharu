use anyhow::Context;
use koharu_llama::llama_backend::LlamaBackend;
use koharu_runtime::{Feature, Hardware, Runtime};
use tokio::sync::OnceCell;

mod backend;
mod image;
mod repository;

pub mod baberu_ocr;
pub mod flux3_klein;
pub mod font_detector;
pub mod hayai_ocr;
pub mod ideogram4_6;
pub mod koharu_layout_highres;
pub mod koharu_layout_rfdetr_seg_2xl;
pub mod lama;
pub mod llm;
pub mod manga_ocr_ar;
pub mod paddle_ocr_vl;
pub mod paddle_ocr_vl_quantized;
pub mod pp_ocr_v6;
pub mod pp_ocr_v6_manga;
pub mod qwen_image;
pub mod qwen_image_uncensored;

pub use koharu_diffusion as diffusion;
pub use koharu_llama as llama;
pub use koharu_runtime::{Backend, Device, DeviceType};
pub use koharu_torch as torch;

static LLAMA: OnceCell<LlamaBackend> = OnceCell::const_new();
static READY: OnceCell<Device> = OnceCell::const_new();

/// Initializes every process-wide native runtime used by Koharu.
///
/// Concurrent callers share one attempt. A failed attempt may be retried; any
/// backend that completed successfully is retained and is not initialized
/// again. Retry timing belongs to the application bootstrap rather than this
/// deterministic, single-attempt API.
#[tracing::instrument(skip_all)]
/// The threads a computation on the CPU uses: `OMP_NUM_THREADS` when it is set, else the
/// processors this process may run on, which follows a container's CPU quota and affinity.
///
/// Left to themselves the native libraries count the processors of the host machine (llama.cpp
/// starts four), so a small container runs more threads than it has processors and they spend
/// their time waiting for each other. Each of them is told this number instead.
#[must_use]
pub fn cpu_threads() -> usize {
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    threads_from(std::env::var("OMP_NUM_THREADS").ok().as_deref(), available)
}

fn threads_from(requested: Option<&str>, available: usize) -> usize {
    requested
        // OpenMP also allows a list, one number for each level of nesting: the first counts.
        .and_then(|value| value.split(',').next())
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|threads| *threads > 0)
        .unwrap_or(available)
}

pub async fn init() -> anyhow::Result<()> {
    READY
        .get_or_try_init(|| async {
            let runtime = Runtime::discover([Feature::Torch, Feature::Llama, Feature::Diffusion])?;
            let device = runtime
                .initialize()
                .await
                .context("failed to initialize runtimes")?;
            koharu_torch::set_num_threads(i32::try_from(cpu_threads()).unwrap_or(i32::MAX));

            LLAMA
                .get_or_try_init(|| async {
                    koharu_llama::send_logs_to_tracing(koharu_llama::LogOptions::default());
                    LlamaBackend::init().context("failed to initialize llama.cpp backend")
                })
                .await?;
            Ok::<Device, anyhow::Error>(device)
        })
        .await?;
    Ok(())
}

/// Returns the runtime-owned device selected for every model backend.
#[must_use]
pub fn device(cpu: bool) -> Device {
    if cpu {
        Device::cpu()
    } else if let Some(device) = READY.get() {
        device.clone()
    } else if let Some(device) = Hardware::discover().device() {
        device.clone()
    } else {
        tracing::warn!("GPU is not available, falling back to CPU");
        Device::cpu()
    }
}

/// Returns the initialized process-wide llama.cpp backend.
#[must_use]
pub fn llama_backend() -> Option<&'static LlamaBackend> {
    LLAMA.get()
}

macro_rules! model_repository {
    ($repository:literal @ $revision:literal { $($name:ident = $filename:literal),+ $(,)? }) => {
        $(
            const $name: koharu_runtime::HuggingFaceFile<'static> =
                koharu_runtime::HuggingFaceFile::pinned(
                    $repository,
                    $revision,
                    $filename,
                );
        )+
    };
}

pub(crate) use model_repository;

#[cfg(test)]
mod thread_tests {
    use super::threads_from;

    #[test]
    fn the_environment_sets_the_threads_and_nonsense_is_ignored() {
        assert_eq!(threads_from(None, 2), 2);
        assert_eq!(threads_from(Some("4"), 2), 4);
        assert_eq!(threads_from(Some(" 3,1"), 2), 3);
        for value in ["", "0", "-1", "many"] {
            assert_eq!(threads_from(Some(value), 2), 2, "{value:?}");
        }
    }
}
