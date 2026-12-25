//! Putting a streamed chat completion back together.
//!
//! A proxy in front of a provider gives up on a request that stays silent too long (Cloudflare
//! answers HTTP 524 after about 100 seconds), which a request of many pages easily does. A
//! streamed answer starts at once and keeps arriving, so the request is asked for as a stream,
//! and the events are joined here into the answer a plain request would have got.

use anyhow::{Result, bail};
use serde_json::{Map, Value, json};

/// The whole answer of a stream of server-sent events, or `None` when `body` is not one (the
/// server ignored `stream` and answered at once). A stream that reports an error, or stops
/// before the answer does, is an error.
pub(super) fn assemble(body: &str) -> Result<Option<String>> {
    let start = body.trim_start();
    if !(start.starts_with("data:") || start.starts_with("event:") || start.starts_with(':')) {
        return Ok(None);
    }
    let mut top = Map::new();
    let (mut content, mut reasoning_content, mut reasoning) =
        (String::new(), String::new(), String::new());
    let mut finish_reason = None;
    let mut done = false;
    for line in body.lines() {
        // Lines that are not data are event names and the comments that keep the line open.
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            done = true;
            break;
        }
        let Ok(event) = serde_json::from_str::<Value>(data) else {
            bail!("the stream holds an event that cannot be read: {:.200}", data);
        };
        if let Some(error) = event.get("error").filter(|error| !error.is_null()) {
            bail!("the stream reported an error: {error}");
        }
        for key in ["id", "model", "usage"] {
            if let Some(value) = event.get(key).filter(|value| !value.is_null()) {
                top.insert(key.to_owned(), value.clone());
            }
        }
        // Only one choice is asked for.
        let Some(choice) = event.pointer("/choices/0") else {
            continue;
        };
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            finish_reason = Some(reason.to_owned());
        }
        let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) else {
            continue;
        };
        append(&mut content, delta.get("content"));
        append(&mut reasoning_content, delta.get("reasoning_content"));
        append(&mut reasoning, delta.get("reasoning"));
    }
    if !done && finish_reason.is_none() {
        bail!("the stream ended before the answer did");
    }
    let mut message = json!({ "role": "assistant", "content": content });
    for (key, text) in [
        ("reasoning_content", reasoning_content),
        ("reasoning", reasoning),
    ] {
        if !text.is_empty() {
            message[key] = Value::String(text);
        }
    }
    top.insert(
        "choices".to_owned(),
        json!([{ "index": 0, "message": message, "finish_reason": finish_reason }]),
    );
    Ok(Some(Value::Object(top).to_string()))
}

/// Adds the text of a piece of content: a string, or a list of text parts.
fn append(text: &mut String, piece: Option<&Value>) {
    match piece {
        Some(Value::String(piece)) => text.push_str(piece),
        Some(Value::Array(parts)) => text.extend(
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str)),
        ),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whole(body: &str) -> Value {
        serde_json::from_str(&assemble(body).unwrap().unwrap()).unwrap()
    }

    #[test]
    fn the_pieces_of_an_answer_are_joined() {
        let answer = whole(concat!(
            ": keep-alive\n\n",
            "data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"hm\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"a\\\":\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"\\\"Thầy\\\"}\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7}}\n\n",
            "data: [DONE]\n\n",
        ));
        assert_eq!(answer["choices"][0]["message"]["content"], "{\"a\":\"Thầy\"}");
        assert_eq!(answer["choices"][0]["message"]["reasoning_content"], "hm");
        assert_eq!(answer["choices"][0]["finish_reason"], "stop");
        assert_eq!(answer["usage"]["prompt_tokens"], 7);
        assert_eq!(answer["model"], "m");
    }

    #[test]
    fn a_plain_answer_is_left_alone() {
        assert!(assemble("{\"choices\":[]}").unwrap().is_none());
    }

    #[test]
    fn a_stream_cut_short_or_reporting_an_error_fails() {
        assert!(assemble("data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n").is_err());
        assert!(assemble("data: {\"error\":{\"message\":\"overloaded\"}}\n").is_err());
    }
}
