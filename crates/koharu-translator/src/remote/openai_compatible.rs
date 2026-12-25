// https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
    time::Duration,
};

use anyhow::Context;
use koharu_secrets::ExposeSecret;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use url::Url;

use super::send_json;
use crate::{
    Error, GenerationConfig, Model, Provider, Result, TranslationRequest, backend::encode_image,
    display_name, prompt,
};

const DEFAULT_BASE_URL: &str = "http://localhost:11434/v1";

/// Sent when the generation settings give no limit. Many servers (NVIDIA NIM among them) fall
/// back to a small default, which a reasoning model spends entirely on thinking before it
/// writes a single character of the answer.
const DEFAULT_MAX_TOKENS: u32 = 16_384;

/// The token limit of a DeepSeek model that thinks, when the settings give none: the thinking
/// and the answer share it.
const DEEPSEEK_THINKING_MAX_TOKENS: u32 = 32_768;

fn is_deepseek(model: &str) -> bool {
    model.to_lowercase().contains("deepseek")
}

/// Asks a DeepSeek model to think as its API documents it: `thinking.type` with
/// `reasoning_effort`, in place of the chat template switch.
fn ask_deepseek_to_think(body: &mut serde_json::Value, effort: &str) {
    if let Some(object) = body.as_object_mut() {
        object.remove("chat_template_kwargs");
        object.insert("thinking".to_owned(), serde_json::json!({ "type": "enabled" }));
        object.insert("reasoning_effort".to_owned(), effort.into());
    }
}

/// Request fields that some OpenAI-compatible servers refuse, in the order they are dropped
/// when the server rejects the request without naming the one it dislikes.
const OPTIONAL_FIELDS: [&str; 5] = [
    "response_format",
    "chat_template_kwargs",
    "reasoning_effort",
    "frequency_penalty",
    "presence_penalty",
];

/// Words in an error message that point at an optional field.
const FIELD_HINTS: [(&str, &[&str]); 5] = [
    (
        "response_format",
        &["response_format", "json_schema", "strict", "guided", "structured"],
    ),
    (
        "chat_template_kwargs",
        &["chat_template_kwargs", "enable_thinking", "template_kwargs"],
    ),
    ("reasoning_effort", &["reasoning_effort", "reasoning"]),
    ("frequency_penalty", &["frequency_penalty"]),
    ("presence_penalty", &["presence_penalty"]),
];

/// How "do not think" is asked. No single field works everywhere, and a server may accept one
/// it does not understand and go on thinking, so the answer is checked and the next way is
/// tried when the model still thought.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThinkingOff {
    /// `reasoning_effort: "none"` with `chat_template_kwargs.enable_thinking: false`.
    Template,
    /// `thinking: {"type": "disabled"}`, the DeepSeek API's own field (also GLM and Kimi).
    Thinking,
    /// `reasoning: {"enabled": false}`, the field of routers such as OpenRouter.
    Reasoning,
}

impl ThinkingOff {
    /// The ways to try for `model`, the likeliest first.
    fn ways(model: &str) -> [Self; 3] {
        if is_deepseek(model) {
            [Self::Thinking, Self::Template, Self::Reasoning]
        } else {
            [Self::Template, Self::Thinking, Self::Reasoning]
        }
    }

    /// Rewrites a body built the `Template` way.
    fn apply(self, body: &mut serde_json::Value) {
        let (field, value) = match self {
            Self::Template => return,
            Self::Thinking => ("thinking", serde_json::json!({ "type": "disabled" })),
            Self::Reasoning => ("reasoning", serde_json::json!({ "enabled": false })),
        };
        if let Some(object) = body.as_object_mut() {
            object.remove("reasoning_effort");
            object.remove("chat_template_kwargs");
            object.insert(field.to_owned(), value);
        }
    }
}

/// The index in `ThinkingOff::ways` that each endpoint and model is at. Past the last one,
/// none of them stopped the thinking.
fn thinking_ways() -> &'static Mutex<HashMap<String, usize>> {
    static WAYS: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();
    WAYS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn remember_way(key: &str, way: usize) {
    if let Ok(mut ways) = thinking_ways().lock() {
        ways.insert(key.to_owned(), way);
    }
}

/// Between the id of an endpoint and the name of a model on it: `nvidia::meta/llama-3`.
const ENDPOINT_SEPARATOR: &str = "::";

/// An OpenAI-compatible server besides the default one. Its models are listed as
/// `{id}::{model}`; its API key is the secret `openai-compatible-{id}` (or the variable
/// `KOHARU_OPENAI_COMPATIBLE_{ID}_API_KEY`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, specta::Type)]
pub struct OpenAiCompatibleEndpoint {
    /// Lowercase letters, digits and dashes: it prefixes the models of the endpoint and names its
    /// secret, so it stays the same when the endpoint is renamed.
    pub id: String,
    /// What the models of this endpoint are listed under.
    pub name: String,
    pub base_url: Option<Url>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(default)]
pub struct OpenAiCompatibleConfig {
    /// The default endpoint: its models and its secret (`openai-compatible`) have no prefix.
    pub base_url: Option<Url>,
    /// The other endpoints.
    pub endpoints: Vec<OpenAiCompatibleEndpoint>,
}

impl Default for OpenAiCompatibleConfig {
    fn default() -> Self {
        Self {
            base_url: Some(
                Url::parse(DEFAULT_BASE_URL).expect("default OpenAI-compatible URL is valid"),
            ),
            endpoints: Vec::new(),
        }
    }
}

/// The name of the secret that holds the API key of the endpoint `id`.
#[must_use]
pub fn endpoint_secret_key(id: &str) -> String {
    format!("openai-compatible-{id}")
}

/// Whether `id` can name an endpoint: it ends up in a secret name and in model names.
#[must_use]
pub fn is_endpoint_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// Where a model lives: the server's base URL and secret, and the model's name on it.
struct Target<'a> {
    base_url: Option<&'a Url>,
    secret: String,
    model: &'a str,
}

fn target<'a>(config: &'a OpenAiCompatibleConfig, model: &'a str) -> Target<'a> {
    if let Some((id, name)) = model.split_once(ENDPOINT_SEPARATOR)
        && let Some(endpoint) = config.endpoints.iter().find(|endpoint| endpoint.id == id)
    {
        return Target {
            base_url: endpoint.base_url.as_ref(),
            secret: endpoint_secret_key(id),
            model: name,
        };
    }
    Target {
        base_url: config.base_url.as_ref(),
        secret: "openai-compatible".to_owned(),
        model,
    }
}

/// One request for a JSON answer: what to ask, the images that go with it (as data URLs), and
/// the JSON schema the answer follows.
#[derive(Clone)]
pub(crate) struct Chat {
    pub(crate) system: String,
    pub(crate) user: String,
    pub(crate) images: Vec<String>,
    pub(crate) schema_name: &'static str,
    pub(crate) schema: serde_json::Value,
}

pub(super) async fn translate(
    client: &Client,
    config: &OpenAiCompatibleConfig,
    model: &str,
    generation: &GenerationConfig,
    request: &TranslationRequest,
) -> Result<Vec<String>> {
    let (system, user) = prompt::prompts(request)?;
    let images = request
        .images()
        .iter()
        .map(|image| encode_image(image).map(|encoded| encoded.data_url()))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let text = chat_json(
        client,
        config,
        model,
        generation,
        Chat {
            system,
            user,
            images,
            schema_name: "manga_translation",
            schema: prompt::schema_for(request),
        },
    )
    .await?;
    Ok(prompt::read_answer("openai-compatible", &text, request)?)
}

/// Sends `chat` to the server and returns the text of the answer, cleaned of the thinking and
/// the markdown fence that reasoning models wrap around a JSON answer.
pub(super) async fn chat_json(
    client: &Client,
    config: &OpenAiCompatibleConfig,
    model: &str,
    generation: &GenerationConfig,
    chat: Chat,
) -> Result<String> {
    let target = target(config, model);
    let model = target.model;
    let api_key = koharu_secrets::get(&target.secret)?;
    let user_content = if chat.images.is_empty() {
        MessageContent::Text(chat.user)
    } else {
        let mut parts = vec![ContentPart::Text { text: chat.user }];
        parts.extend(chat.images.into_iter().map(|url| ContentPart::ImageUrl {
            image_url: ImageUrl { url },
        }));
        MessageContent::Parts(parts)
    };
    let body = ChatRequest {
        model,
        messages: [
            Message {
                role: "system",
                content: MessageContent::Text(chat.system),
            },
            Message {
                role: "user",
                content: user_content,
            },
        ],
        temperature: generation.temperature,
        top_p: generation.top_p,
        max_tokens: Some(generation.max_tokens.unwrap_or(
            if generation.reasoning == Some(true) && is_deepseek(model) {
                DEEPSEEK_THINKING_MAX_TOKENS
            } else {
                DEFAULT_MAX_TOKENS
            },
        )),
        frequency_penalty: generation.frequency_penalty,
        presence_penalty: generation.presence_penalty,
        reasoning_effort: generation
            .reasoning
            .map(|enabled| if enabled { "medium" } else { "none" }),
        // Reasoning models of vLLM and NVIDIA NIM switch thinking through the chat template.
        chat_template_kwargs: generation.reasoning.map(|enabled| ChatTemplateKwargs {
            enable_thinking: enabled,
        }),
        response_format: ResponseFormat {
            kind: "json_schema",
            json_schema: JsonSchema {
                name: chat.schema_name,
                strict: true,
                schema: chat.schema,
            },
        },
    };
    let body = serde_json::to_value(&body).context("failed to encode the request")?;
    let url = endpoint(target.base_url, "chat/completions");
    let key = format!("{url}|{model}");
    let mut dropped = remembered_drops(&key);
    let ways = ThinkingOff::ways(model);
    let thinking_off = generation.reasoning == Some(false);
    let mut way = thinking_ways()
        .lock()
        .ok()
        .and_then(|ways| ways.get(&key).copied())
        .unwrap_or(0);
    // Whether the answer is asked for as a stream (see `stream`), and with its token counts.
    let mut streams = true;
    let mut counts_usage = true;
    loop {
        let mut whole = body.clone();
        if generation.reasoning == Some(true) && is_deepseek(model) {
            ask_deepseek_to_think(&mut whole, generation.reasoning_effort.as_str());
        }
        let asks_thinking = whole.get("thinking").is_some() && !dropped.contains(&"thinking");
        let mut sent = without_fields(&whole, &dropped);
        if thinking_off {
            // With every way tried in vain, the likeliest one is sent.
            ways.get(way).unwrap_or(&ways[0]).apply(&mut sent);
        }
        if streams {
            sent["stream"] = true.into();
            if counts_usage {
                sent["stream_options"] = serde_json::json!({ "include_usage": true });
            }
        }
        let http = client.post(&url).json(&sent);
        let http = match &api_key {
            Some(api_key) => http.bearer_auth(api_key.expose_secret()),
            None => http,
        };
        let response: ChatResponse = match send_json("openai-compatible", http).await {
            Ok(response) => response,
            Err(error) => {
                // A server that refuses to stream, or to count the tokens of a stream.
                if let Error::Api {
                    status: 400 | 422,
                    message,
                    ..
                } = &error
                {
                    let message = message.to_ascii_lowercase().replace("upstream", "");
                    if counts_usage && message.contains("stream_options") {
                        counts_usage = false;
                        continue;
                    }
                    if streams && message.contains("stream") {
                        streams = false;
                        continue;
                    }
                }
                let (more, next_way) = match &error {
                    Error::Api {
                        status, message, ..
                    } if matches!(*status, 400 | 422) => {
                        // A way other than the first field set adds a field of its own, which
                        // the server may name, or may be the one it refuses without saying.
                        let own_field = thinking_off
                            && ways.get(way).is_some_and(|w| *w != ThinkingOff::Template);
                        if own_field && names_thinking(message) {
                            (Vec::new(), true)
                        } else if asks_thinking && refuses_thinking_field(message) {
                            (vec!["thinking"], false)
                        } else {
                            let more = rejected_fields(message, &dropped);
                            let next = own_field && more.is_empty() && !is_unrelated(message);
                            (more, next)
                        }
                    }
                    _ => (Vec::new(), false),
                };
                if next_way {
                    way += 1;
                    tracing::warn!(
                        "openai-compatible server rejected the switch for thinking; trying another"
                    );
                    remember_way(&key, way);
                    continue;
                }
                if more.is_empty() {
                    return Err(error);
                }
                tracing::warn!(
                    fields = ?more,
                    "openai-compatible server rejected optional request fields; sending again without them"
                );
                dropped.extend(more);
                continue;
            }
        };
        remember_drops(&key, &dropped);
        let thought = response.thought();
        let choice = response
            .choices
            .into_iter()
            .next()
            .context("OpenAI-compatible backend returned no choices")?;
        let answer = answer_text(choice);
        if thinking_off && thought && way < ways.len() {
            way += 1;
            remember_way(&key, way);
            if way < ways.len() {
                tracing::warn!(
                    next = ?ways[way],
                    "the model still thought with reasoning off; asking it another way"
                );
                // An answer that did arrive is kept: only the next request changes.
                if answer.is_err() {
                    continue;
                }
            } else {
                tracing::warn!(
                    "no known way turns the thinking of this model off; raise the maximum tokens"
                );
            }
        }
        return Ok(answer?);
    }
}

/// What the server refused before for this endpoint and model, so that a later request does
/// not fail the same way again.
fn drops() -> &'static Mutex<HashMap<String, Vec<&'static str>>> {
    static DROPS: OnceLock<Mutex<HashMap<String, Vec<&'static str>>>> = OnceLock::new();
    DROPS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn remembered_drops(key: &str) -> Vec<&'static str> {
    drops()
        .lock()
        .ok()
        .and_then(|drops| drops.get(key).cloned())
        .unwrap_or_default()
}

fn remember_drops(key: &str, dropped: &[&'static str]) {
    if dropped.is_empty() {
        return;
    }
    if let Ok(mut drops) = drops().lock() {
        drops.insert(key.to_owned(), dropped.to_vec());
    }
}

/// The body without the fields in `dropped`.
fn without_fields(body: &serde_json::Value, dropped: &[&str]) -> serde_json::Value {
    let mut body = body.clone();
    if let Some(object) = body.as_object_mut() {
        for field in dropped {
            object.remove(*field);
        }
    }
    body
}

/// Whether an error is about something that leaving out a field cannot fix.
fn is_unrelated(message: &str) -> bool {
    let message = message.to_lowercase();
    ["api key", "api_key", "authorization", "image", "model", "token", "context"]
        .iter()
        .any(|word| message.contains(word))
}

fn names_thinking(message: &str) -> bool {
    let message = message.to_lowercase();
    message.contains("thinking") || message.contains("reasoning")
}

/// Whether the message is about the `thinking` field itself, not `enable_thinking`.
fn refuses_thinking_field(message: &str) -> bool {
    message
        .to_lowercase()
        .replace("enable_thinking", "")
        .contains("thinking")
}

/// The optional fields a 400 or 422 answer is about. When it names none of them, the next
/// field of `OPTIONAL_FIELDS` is tried (unless the message is about something else a retry
/// cannot fix, such as the key, the image or the model), so a server that refuses a field
/// without saying which one still ends up with a request it accepts.
fn rejected_fields(message: &str, dropped: &[&'static str]) -> Vec<&'static str> {
    let message = message.to_lowercase();
    let named: Vec<&'static str> = FIELD_HINTS
        .iter()
        .filter(|(field, hints)| {
            !dropped.contains(field) && hints.iter().any(|hint| message.contains(hint))
        })
        .map(|(field, _)| *field)
        .collect();
    if !named.is_empty() {
        return named;
    }
    if is_unrelated(&message) {
        return Vec::new();
    }
    OPTIONAL_FIELDS
        .iter()
        .copied()
        .find(|field| !dropped.contains(field))
        .into_iter()
        .collect()
}

/// The text of the answer. Reasoning models may leave `content` empty: when the token limit
/// ended the thinking, there is no answer at all (said so, instead of a bare "no content"); and
/// when the server did not split the thinking from the answer, the answer is in the reasoning
/// text.
fn answer_text(choice: Choice) -> anyhow::Result<String> {
    let message = choice.message;
    let content = message.content.map(Content::text).unwrap_or_default();
    let cleaned = clean_output(&content);
    if !cleaned.trim().is_empty() {
        return Ok(cleaned);
    }
    for reasoning in [message.reasoning_content, message.reasoning]
        .into_iter()
        .flatten()
    {
        if let Some(object) = last_translations_object(&reasoning) {
            return Ok(object.to_owned());
        }
    }
    if choice.finish_reason.as_deref() == Some("length") {
        anyhow::bail!(
            "OpenAI-compatible backend reached the token limit before it wrote an answer; the \
             model spent its tokens on thinking. Turn reasoning off or raise the maximum tokens."
        );
    }
    anyhow::bail!("OpenAI-compatible backend returned no message content")
}

/// Removes what reasoning models wrap around the JSON: a thinking block that was left in the
/// text, and one surrounding markdown fence. A response that is still not JSON after this is
/// reported as invalid, like any other.
fn clean_output(text: &str) -> String {
    let mut text = text.trim();
    if let Some(end) = text.rfind("</think>") {
        text = text[end + "</think>".len()..].trim();
    } else if text.starts_with("<think>") {
        // The thinking never ended: there is no answer in it.
        return String::new();
    }
    if let Some(rest) = text.strip_prefix("```") {
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        if let Some(body) = rest.trim().strip_suffix("```") {
            text = body.trim();
        }
    }
    text.to_owned()
}

/// The last `{ "translations": ... }` object in a text that mixes thinking and an answer.
fn last_translations_object(text: &str) -> Option<&str> {
    let key = text.rfind("\"translations\"")?;
    let start = text[..key].rfind('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, c) in text[start..].char_indices() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let object = &text[start..=start + offset];
                    return serde_json::from_str::<serde_json::Value>(object)
                        .is_ok()
                        .then_some(object);
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) async fn models(client: &Client, config: &OpenAiCompatibleConfig) -> Result<Vec<Model>> {
    let default = list_models(client, config.base_url.as_ref(), "openai-compatible").await;
    let mut models = Vec::new();
    match default {
        Ok(ids) => models.extend(ids.into_iter().map(|id| Model {
            provider: Provider::OpenAiCompatible,
            name: display_name(&id),
            model: Some(id),
            quantizations: Vec::new(),
            vision: true,
            reasoning: true,
        })),
        // With no other endpoint the error is the answer; with others, the default server
        // (often the one of this machine, which nobody started) must not hide them.
        Err(error) if config.endpoints.is_empty() => return Err(error),
        Err(error) => {
            tracing::debug!(error = %format!("{error:#}"), "the default OpenAI-compatible endpoint listed no models");
        }
    }
    for endpoint in &config.endpoints {
        match list_models(
            client,
            endpoint.base_url.as_ref(),
            &endpoint_secret_key(&endpoint.id),
        )
        .await
        {
            Ok(ids) => models.extend(ids.into_iter().map(|id| Model {
                provider: Provider::OpenAiCompatible,
                name: format!("{} · {}", endpoint.name, display_name(&id)),
                model: Some(format!("{}{ENDPOINT_SEPARATOR}{id}", endpoint.id)),
                quantizations: Vec::new(),
                vision: true,
                reasoning: true,
            })),
            Err(error) => tracing::warn!(
                endpoint = %endpoint.id,
                error = %format!("{error:#}"),
                "failed to list the models of an OpenAI-compatible endpoint"
            ),
        }
    }
    Ok(models)
}

/// The ids of the models a server lists.
async fn list_models(client: &Client, base_url: Option<&Url>, secret: &str) -> Result<Vec<String>> {
    let api_key = koharu_secrets::get(secret)?;
    // A hosted server (NVIDIA lists over a hundred models) takes longer than the 5 seconds of
    // the client that discovers local servers.
    let request = client
        .get(endpoint(base_url, "models"))
        .timeout(Duration::from_secs(30));
    let request = match api_key {
        Some(api_key) => request.bearer_auth(api_key.expose_secret()),
        None => request,
    };
    let response: ModelsResponse = send_json("openai-compatible", request).await?;
    Ok(response.data.into_iter().map(|model| model.id).collect())
}

fn endpoint(base_url: Option<&Url>, suffix: &str) -> String {
    let base_url = base_url.map_or(DEFAULT_BASE_URL, Url::as_str);
    format!(
        "{}/{}",
        base_url.trim_end_matches('/'),
        suffix.trim_start_matches('/')
    )
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: [Message; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    response_format: ResponseFormat,
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
    json_schema: JsonSchema,
}

#[derive(Serialize)]
struct JsonSchema {
    name: &'static str,
    strict: bool,
    schema: serde_json::Value,
}

#[derive(Serialize)]
struct Message {
    role: &'static str,
    content: MessageContent,
}

#[derive(Serialize)]
#[serde(untagged)]
enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Serialize)]
struct ImageUrl {
    url: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

impl ChatResponse {
    /// Whether the model thought before answering: it reports reasoning tokens, or, where no
    /// count is given, sends the text of its thinking.
    fn thought(&self) -> bool {
        let counted = self
            .usage
            .as_ref()
            .and_then(|usage| usage.completion_tokens_details.as_ref())
            .and_then(|details| details.reasoning_tokens);
        if let Some(tokens) = counted {
            return tokens > 0;
        }
        self.choices.iter().any(|choice| {
            let message = &choice.message;
            [&message.reasoning_content, &message.reasoning]
                .into_iter()
                .flatten()
                .any(|text| !text.trim().is_empty())
                || matches!(&message.content, Some(Content::Text(text)) if text.contains("</think>"))
        })
    }
}

#[derive(Deserialize)]
struct Usage {
    #[serde(default)]
    completion_tokens_details: Option<TokenDetails>,
}

#[derive(Deserialize)]
struct TokenDetails {
    #[serde(default)]
    reasoning_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ResponseMessage {
    #[serde(default)]
    content: Option<Content>,
    /// The thinking of a reasoning model, under the name vLLM and NVIDIA NIM use.
    #[serde(default)]
    reasoning_content: Option<String>,
    /// The same, under the name other servers use.
    #[serde(default)]
    reasoning: Option<String>,
}

/// A message content: a string, or (on some servers) a list of text parts.
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<ContentText>),
}

#[derive(Deserialize)]
struct ContentText {
    #[serde(default)]
    text: Option<String>,
}

impl Content {
    fn text(self) -> String {
        match self {
            Self::Text(text) => text,
            Self::Parts(parts) => parts.into_iter().filter_map(|part| part.text).collect(),
        }
    }
}

#[derive(Deserialize)]
struct ModelsResponse {
    data: Vec<ListedModel>,
}

#[derive(Deserialize)]
struct ListedModel {
    id: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_of_another_endpoint_is_found_by_its_prefix() {
        let config = OpenAiCompatibleConfig {
            endpoints: vec![OpenAiCompatibleEndpoint {
                id: "nvidia".into(),
                name: "NVIDIA".into(),
                base_url: Some(Url::parse("https://integrate.api.nvidia.com/v1").unwrap()),
            }],
            ..OpenAiCompatibleConfig::default()
        };
        let other = target(&config, "nvidia::meta/llama-3");
        assert_eq!(other.model, "meta/llama-3");
        assert_eq!(other.secret, "openai-compatible-nvidia");
        assert_eq!(other.base_url.unwrap().as_str(), "https://integrate.api.nvidia.com/v1");
        // A bare name, or a prefix that names no endpoint, is a model of the default one.
        let plain = target(&config, "llama3:8b");
        assert_eq!((plain.model, plain.secret.as_str()), ("llama3:8b", "openai-compatible"));
        assert_eq!(target(&config, "nobody::x").model, "nobody::x");
        assert!(is_endpoint_id("my-server2") && !is_endpoint_id("My Server") && !is_endpoint_id(""));
    }

    #[test]
    fn endpoint_preserves_base_path() {
        let url = Url::parse("http://localhost:1234/v1").unwrap();
        assert_eq!(
            endpoint(Some(&url), "models"),
            "http://localhost:1234/v1/models"
        );
    }

    #[test]
    fn serializes_compatible_request_contract() {
        let body = ChatRequest {
            model: "model",
            messages: [
                Message {
                    role: "system",
                    content: MessageContent::Text("system".to_owned()),
                },
                Message {
                    role: "user",
                    content: MessageContent::Text("user".to_owned()),
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: Some(1024),
            frequency_penalty: None,
            presence_penalty: None,
            reasoning_effort: Some("none"),
            chat_template_kwargs: Some(ChatTemplateKwargs {
                enable_thinking: false,
            }),
            response_format: ResponseFormat {
                kind: "json_schema",
                json_schema: JsonSchema {
                    name: "manga_translation",
                    strict: true,
                    schema: prompt::output_schema(2),
                },
            },
        };
        let value = serde_json::to_value(body).unwrap();

        assert_eq!(value["max_tokens"], 1024);
        assert_eq!(value["reasoning_effort"], "none");
        assert_eq!(value["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(value["response_format"]["type"], "json_schema");
        assert_eq!(value["response_format"]["json_schema"]["strict"], true);
        assert_eq!(
            value["response_format"]["json_schema"]["schema"]["properties"]["translations"]["maxItems"],
            2
        );
    }

    #[test]
    fn serializes_text_before_an_attached_image() {
        let content = MessageContent::Parts(vec![
            ContentPart::Text {
                text: "translate".to_owned(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/jpeg;base64,image".to_owned(),
                },
            },
        ]);
        let value = serde_json::to_value(content).unwrap();

        assert_eq!(
            value[0],
            serde_json::json!({ "type": "text", "text": "translate" })
        );
        assert_eq!(value[1]["type"], "image_url");
        assert_eq!(value[1]["image_url"]["url"], "data:image/jpeg;base64,image");
    }

    fn choice(content: Option<&str>, reasoning: Option<&str>, finish: Option<&str>) -> Choice {
        Choice {
            message: ResponseMessage {
                content: content.map(|text| Content::Text(text.to_owned())),
                reasoning_content: reasoning.map(str::to_owned),
                reasoning: None,
            },
            finish_reason: finish.map(str::to_owned),
        }
    }

    const ANSWER: &str = r#"{"translations":[{"id":0,"text":"Chào"}]}"#;

    #[test]
    fn the_answer_is_taken_from_content_without_thinking_or_fences() {
        let fenced = format!("```json\n{ANSWER}\n```");
        let thinking = format!("<think>hmm {{ not json }}</think>\n{ANSWER}");
        for content in [ANSWER, fenced.as_str(), thinking.as_str()] {
            let text = answer_text(choice(Some(content), None, Some("stop"))).unwrap();
            assert_eq!(text, ANSWER, "{content}");
        }
    }

    #[test]
    fn an_answer_that_a_server_left_in_the_reasoning_text_is_found() {
        let reasoning = format!("Draft: {{\"translations\":[{{\"id\":0,\"text\":\"a\"}}]}} final: {ANSWER}");
        for content in [None, Some(""), Some("  ")] {
            let text = answer_text(choice(content, Some(&reasoning), Some("stop"))).unwrap();
            assert_eq!(text, ANSWER);
        }
    }

    #[test]
    fn a_response_cut_off_while_thinking_says_so() {
        let error = answer_text(choice(None, Some("let me think"), Some("length"))).unwrap_err();
        assert!(error.to_string().contains("token limit"), "{error}");
        let unfinished = answer_text(choice(Some("<think>still"), None, Some("length"))).unwrap_err();
        assert!(unfinished.to_string().contains("token limit"));
        let empty = answer_text(choice(None, None, Some("stop"))).unwrap_err();
        assert!(empty.to_string().contains("no message content"));
    }

    #[test]
    fn content_may_be_a_list_of_text_parts() {
        let value = serde_json::json!({
            "choices": [{"message": {"content": [{"type": "text", "text": ANSWER}]}, "finish_reason": "stop"}]
        });
        let response: ChatResponse = serde_json::from_value(value).unwrap();
        let text = answer_text(response.choices.into_iter().next().unwrap()).unwrap();
        assert_eq!(text, ANSWER);
    }

    #[test]
    fn a_rejected_field_is_found_in_the_message_or_by_elimination() {
        let none: [&'static str; 0] = [];
        assert_eq!(
            rejected_fields("Unsupported value: 'response_format.json_schema.strict'", &none),
            ["response_format"]
        );
        assert_eq!(
            rejected_fields("extra inputs are not permitted: chat_template_kwargs", &none),
            ["chat_template_kwargs"]
        );
        // No field named: the next one is tried; nothing is left to try at the end.
        assert_eq!(rejected_fields("Bad request", &none), ["response_format"]);
        assert_eq!(
            rejected_fields("Bad request", &["response_format"]),
            ["chat_template_kwargs"]
        );
        assert!(rejected_fields("Bad request", &OPTIONAL_FIELDS).is_empty());
        // Problems that a retry without a field cannot fix.
        assert!(rejected_fields("Invalid API key provided", &none).is_empty());
        assert!(rejected_fields("image is too large", &none).is_empty());
    }

    #[test]
    fn deepseek_is_asked_its_own_way_and_others_as_before() {
        let body = serde_json::json!({
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let mut deepseek = body.clone();
        ThinkingOff::ways("deepseek/DeepSeek-V4.1-Flash")[0].apply(&mut deepseek);
        assert_eq!(deepseek, serde_json::json!({"thinking": {"type": "disabled"}}));
        let mut other = body.clone();
        ThinkingOff::ways("qwen3")[0].apply(&mut other);
        assert_eq!(other, body);
    }

    #[test]
    fn deepseek_thinks_as_its_api_documents() {
        let mut body = serde_json::json!({
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": true},
        });
        ask_deepseek_to_think(&mut body, "low");
        assert_eq!(
            body,
            serde_json::json!({"thinking": {"type": "enabled"}, "reasoning_effort": "low"})
        );
        assert!(refuses_thinking_field("unknown field `thinking`"));
        assert!(!refuses_thinking_field("enable_thinking is not supported"));
    }

    #[test]
    fn thinking_is_seen_in_the_count_or_the_text() {
        let response = |message: serde_json::Value, usage: serde_json::Value| -> ChatResponse {
            serde_json::from_value(
                serde_json::json!({"choices": [{"message": message}], "usage": usage}),
            )
            .unwrap()
        };
        let counted = |n| serde_json::json!({"completion_tokens_details": {"reasoning_tokens": n}});
        let null = serde_json::Value::Null;
        let thinking = serde_json::json!({"content": "1", "reasoning_content": "hm"});
        let plain = serde_json::json!({"content": "1", "reasoning_content": null});
        assert!(response(plain.clone(), counted(43)).thought());
        assert!(response(thinking.clone(), null.clone()).thought());
        assert!(!response(thinking, counted(0)).thought());
        assert!(!response(plain, null).thought());
    }

    #[test]
    fn dropped_fields_leave_the_rest_of_the_body() {
        let body = serde_json::json!({"model": "m", "response_format": {}, "max_tokens": 5});
        let value = without_fields(&body, &["response_format", "reasoning_effort"]);
        assert_eq!(value, serde_json::json!({"model": "m", "max_tokens": 5}));
    }
}

#[cfg(test)]
mod streamed_answer_tests {
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    use super::*;

    #[tokio::test]
    async fn a_streamed_answer_is_read_like_a_plain_one() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = socket.read(&mut [0u8; 4096]).await;
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            for part in [
                "data: {\"choices\":[{\"delta\":{\"content\":\"xin \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"chào\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n",
            ] {
                tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                socket.write_all(part.as_bytes()).await.unwrap();
            }
        });
        let request = reqwest::Client::new().post(url).body("{}");
        let answer: ChatResponse = send_json("test", request).await.unwrap();
        let choice = answer.choices.into_iter().next().unwrap();
        assert_eq!(choice.message.content.unwrap().text(), "xin chào");
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
    }
}
