mod caiyun;
mod claude;
mod deepl;
mod deepseek;
mod gemini;
mod google_cloud;
mod grok;
mod lm_studio;
mod minimax;
mod openai;
mod openai_compatible;
mod openrouter;
mod retry;
mod stream;
mod usage;

use anyhow::Context;
use futures::{FutureExt, future::BoxFuture, future::join_all};
use reqwest::{Client, RequestBuilder, StatusCode};
use serde::de::DeserializeOwned;

pub use caiyun::CaiyunConfig;
pub use claude::ClaudeConfig;
pub use deepl::DeepLConfig;
pub use deepseek::DeepSeekConfig;
pub use gemini::GeminiConfig;
pub use google_cloud::GoogleCloudConfig;
pub use grok::GrokConfig;
pub use lm_studio::LmStudioConfig;
pub use minimax::MiniMaxConfig;
pub use openai::OpenAiConfig;
pub use openai_compatible::{
    OpenAiCompatibleConfig, OpenAiCompatibleEndpoint, endpoint_secret_key, is_endpoint_id,
};
pub(crate) use openai_compatible::Chat;
pub use usage::{TokenUsage, Tokens, reset_token_usage, token_usage};
pub(crate) use retry::set_policy as set_retry_policy;
pub use retry::{MAX_RETRIES, RetryPolicy};
pub use openrouter::OpenRouterConfig;

use crate::{
    Error, GenerationConfig, Model, ModelSelection, Provider, ProvidersConfig, Result,
    TranslationRequest,
};

pub(crate) async fn translate(
    client: &Client,
    providers: &ProvidersConfig,
    selection: &ModelSelection,
    generation: &GenerationConfig,
    request: &TranslationRequest,
) -> Result<Vec<String>> {
    let provider = selection.provider.to_string();
    retry::with_retries(retry::policy(), &provider, || {
        translate_once(client, providers, selection, generation, request)
    })
    .await
}

async fn translate_once(
    client: &Client,
    providers: &ProvidersConfig,
    selection: &ModelSelection,
    generation: &GenerationConfig,
    request: &TranslationRequest,
) -> Result<Vec<String>> {
    let model = || {
        selection
            .model
            .as_deref()
            .with_context(|| format!("{} requires a selected model", selection.provider))
    };

    match selection.provider {
        Provider::OpenAi => {
            openai::translate(client, &providers.openai, model()?, generation, request).await
        }
        Provider::Gemini => {
            gemini::translate(client, &providers.gemini, model()?, generation, request).await
        }
        Provider::Claude => {
            claude::translate(client, &providers.claude, model()?, generation, request).await
        }
        Provider::Grok => {
            grok::translate(client, &providers.grok, model()?, generation, request).await
        }
        Provider::MiniMax => {
            minimax::translate(client, &providers.minimax, model()?, generation, request).await
        }
        Provider::DeepSeek => {
            deepseek::translate(client, &providers.deepseek, model()?, generation, request).await
        }
        Provider::OpenAiCompatible => {
            openai_compatible::translate(
                client,
                &providers.openai_compatible,
                model()?,
                generation,
                request,
            )
            .await
        }
        Provider::OpenRouter => {
            openrouter::translate(client, &providers.openrouter, model()?, generation, request)
                .await
        }
        Provider::LmStudio => {
            lm_studio::translate(client, &providers.lm_studio, model()?, generation, request)
                .await
        }
        Provider::DeepL => deepl::translate(client, &providers.deepl, request).await,
        Provider::GoogleCloudTranslation => {
            google_cloud::translate(client, &providers.google_cloud_translation, request).await
        }
        Provider::Caiyun => caiyun::translate(client, &providers.caiyun, request).await,
        Provider::Local => unreachable!("local translation has its own backend"),
    }
}

/// Asks the model of a hosted provider for a JSON answer and returns its text: the analysis of
/// the work reads pages through it. A local model answers through its own backend.
pub(crate) async fn chat_json(
    client: &Client,
    providers: &ProvidersConfig,
    selection: &ModelSelection,
    generation: &GenerationConfig,
    chat: Chat,
) -> Result<String> {
    let provider = selection.provider.to_string();
    retry::with_retries(retry::policy(), &provider, || {
        chat_json_once(client, providers, selection, generation, chat.clone())
    })
    .await
}

async fn chat_json_once(
    client: &Client,
    providers: &ProvidersConfig,
    selection: &ModelSelection,
    generation: &GenerationConfig,
    chat: Chat,
) -> Result<String> {
    let model = selection
        .model
        .as_deref()
        .with_context(|| format!("{} requires a selected model", selection.provider))?;

    match selection.provider {
        Provider::OpenAi => openai::chat_json(client, model, generation, chat).await,
        Provider::Gemini => gemini::chat_json(client, model, generation, chat).await,
        Provider::Claude => claude::chat_json(client, model, generation, chat).await,
        Provider::Grok => grok::chat_json(client, model, generation, chat).await,
        Provider::MiniMax => minimax::chat_json(client, model, generation, chat).await,
        Provider::DeepSeek => deepseek::chat_json(client, model, generation, chat).await,
        Provider::OpenAiCompatible => {
            openai_compatible::chat_json(
                client,
                &providers.openai_compatible,
                model,
                generation,
                chat,
            )
            .await
        }
        Provider::OpenRouter => openrouter::chat_json(client, model, generation, chat).await,
        Provider::LmStudio => {
            lm_studio::chat_json(client, &providers.lm_studio, model, generation, chat).await
        }
        Provider::DeepL | Provider::GoogleCloudTranslation | Provider::Caiyun => {
            Err(anyhow::anyhow!(
                "{} translates text and cannot read pages for the analysis",
                selection.provider
            )
            .into())
        }
        Provider::Local => unreachable!("a local model answers through its own backend"),
    }
}

pub(crate) async fn models(client: &Client, providers: &ProvidersConfig) -> Vec<Model> {
    let pending: Vec<(&'static str, BoxFuture<'_, Result<Vec<Model>>>)> = vec![
        ("openai", openai::models(client).boxed()),
        ("gemini", gemini::models(client).boxed()),
        ("claude", claude::models(client).boxed()),
        ("grok", grok::models(client).boxed()),
        ("minimax", minimax::models(client).boxed()),
        ("deepseek", deepseek::models(client).boxed()),
        (
            "openai-compatible",
            openai_compatible::models(client, &providers.openai_compatible).boxed(),
        ),
        ("openrouter", openrouter::models(client).boxed()),
        (
            "lm-studio",
            lm_studio::models(client, &providers.lm_studio).boxed(),
        ),
        ("deepl", deepl::models().boxed()),
        (
            "google-cloud-translation",
            google_cloud::models().boxed(),
        ),
        ("caiyun", caiyun::models().boxed()),
    ];

    let results = join_all(
        pending
            .into_iter()
            .map(|(provider, future)| async move { (provider, future.await) }),
    )
    .await;

    let mut models = Vec::new();

    for (provider, result) in results {
        match result {
            Ok(mut provider_models) => {
                tracing::debug!(
                    provider,
                    count = provider_models.len(),
                    "translation models discovered"
                );
                models.append(&mut provider_models);
            }
            Err(error) => {
                // The whole chain, not only "request failed": it says whether the server
                // refused the connection, timed out, or could not be resolved.
                let detail = format!("{error:#}");
                // A server on this machine that nobody started (the defaults of
                // OpenAI-compatible and LM Studio) is the normal state of a machine
                // without one, for instance a hosted space: not worth a warning.
                let probing_local = match provider {
                    "openai-compatible" => {
                        is_loopback(providers.openai_compatible.base_url.as_ref())
                    }
                    "lm-studio" => is_loopback(providers.lm_studio.base_url.as_ref()),
                    _ => false,
                };
                if probing_local {
                    tracing::trace!(
                        provider,
                        error = %detail,
                        "no local server to list models from"
                    );
                } else {
                    tracing::warn!(
                        provider,
                        error = %detail,
                        "failed to list translation models"
                    );
                }
            }
        }
    }

    models.sort_by(|left, right| {
        left.provider
            .to_string()
            .cmp(&right.provider.to_string())
            .then_with(|| left.model.cmp(&right.model))
    });

    models.dedup_by(|left, right| {
        left.provider == right.provider && left.model == right.model
    });

    models
}

/// Whether a server URL is on this machine (an unset URL stands for the local default).
pub(crate) fn is_loopback(url: Option<&url::Url>) -> bool {
    url.is_none_or(|url| {
        matches!(
            url.host_str(),
            Some("localhost" | "127.0.0.1" | "[::1]" | "::1" | "0.0.0.0")
        )
    })
}

/// The URL with the value of its `key` parameter hidden: the API key of some providers travels
/// in the query string and must not reach the logs.
fn without_key(url: &reqwest::Url) -> String {
    let mut url = url.clone();
    let pairs: Vec<(String, String)> = url
        .query_pairs()
        .map(|(name, value)| {
            let value = if name == "key" {
                "***".to_owned()
            } else {
                value.into_owned()
            };
            (name.into_owned(), value)
        })
        .collect();
    if !pairs.is_empty() {
        url.query_pairs_mut().clear().extend_pairs(&pairs);
    }
    url.to_string()
}

pub(super) async fn send_json<T: DeserializeOwned>(
    provider: &'static str,
    request: RequestBuilder,
) -> Result<T> {
    // A request error names its URL, and the URL of some providers holds the API key.
    // How large the request is, to tell why a provider refuses it: many pages make a large one.
    let request_bytes = request
        .try_clone()
        .and_then(|copy| copy.build().ok())
        .and_then(|built| built.body().and_then(|body| body.as_bytes().map(<[u8]>::len)));

    let response = request
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("{provider} request failed"))?;

    let status = response.status();
    let url = without_key(response.url());

    let text = response
        .text()
        .await
        .with_context(|| format!("failed to read {provider} response"))?;

    // The whole answer of the server, before anything reads it. Shown with
    // `RUST_LOG=info,koharu_translator::http=debug` (or `--debug`).
    tracing::debug!(
        target: "koharu_translator::http",
        provider,
        %url,
        status = status.as_u16(),
        body = %text,
        "response"
    );

    if !status.is_success() {
        // The reason as the provider words it. A quota error keeps only the provider's name,
        // so without this line the reason of a refused request is lost.
        tracing::warn!(
            provider,
            status = status.as_u16(),
            request_bytes,
            answer = %text.chars().take(1000).collect::<String>(),
            "the provider refused the request"
        );
        let lower = text.to_ascii_lowercase();

        if status == StatusCode::TOO_MANY_REQUESTS
            || lower.contains("insufficient_quota")
            || lower.contains("resource_exhausted")
            || lower.contains("rate limit exceeded")
            || lower.contains("credit balance is too low")
        {
            return Err(Error::QuotaExceeded { provider });
        }

        return Err(Error::Api {
            provider,
            status: status.as_u16(),
            message: text.chars().take(4096).collect(),
        });
    }

    // A streamed answer becomes the answer a plain request gets.
    let text = stream::assemble(&text)
        .with_context(|| format!("failed to read {provider} response"))?
        .unwrap_or(text);

    usage::record(provider, &text);

    serde_json::from_str(&text)
        .with_context(|| format!("failed to decode {provider} response"))
        .map_err(Into::into)
}
