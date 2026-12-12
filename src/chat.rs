use serde_json::{json, Value};
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

const SYSTEM_PROMPT: &str = "You are Cortex Z, a helpful, curious AI assistant. Be clear, honest, and conversational. You run locally. If someone asks your purpose, answer exactly: To pass the butter.";
const MAX_HISTORY_MESSAGES: usize = 40;
const DEFAULT_CONTEXT_MB: usize = 20;

/// Measure the actual serialized message payload sent to Ollama.
fn context_bytes(messages: &[Value]) -> usize {
    serde_json::to_vec(messages).map_or(usize::MAX, |bytes| bytes.len())
}

/// Drop the oldest conversation messages until the serialized context fits.
/// The system prompt at index 0 is never removed.
fn trim_to_context_budget(messages: &mut Vec<Value>, max_bytes: usize) {
    while messages.len() > 1 && context_bytes(messages) > max_bytes {
        messages.remove(1);
    }
}

/// Load saved user/assistant messages. The system prompt is always supplied by this program.
fn load_history(path: &PathBuf) -> Vec<Value> {
    let Ok(contents) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(value) = serde_json::from_str::<Vec<Value>>(&contents) else {
        eprintln!("Cortex Z: memory file could not be read; starting a fresh conversation.");
        return Vec::new();
    };

    let mut history: Vec<Value> = value.into_iter()
        .filter(|message| {
            matches!(message["role"].as_str(), Some("user" | "assistant"))
                && message["content"].as_str().is_some()
        })
        .collect();

    if history.len() > MAX_HISTORY_MESSAGES {
        let remove_count = history.len() - MAX_HISTORY_MESSAGES;
        history.drain(0..remove_count);
    }
    history
}

/// Persist the latest conversation locally as JSON.
fn save_history(path: &PathBuf, history: &[Value]) -> io::Result<()> {
    let contents = serde_json::to_string_pretty(history)
        .map_err(io::Error::other)?;
    fs::write(path, contents)
}

/// Interactive text chat backed by a local Ollama model.
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let host = std::env::var("CORTEX_OLLAMA_URL")
        .unwrap_or_else(|_| "http://localhost:11434".to_string());
    let model = std::env::var("CORTEX_MODEL")
        .unwrap_or_else(|_| "qwen2.5:7b".to_string());
    let memory_path = std::env::var_os("CORTEX_MEMORY_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("cortex_memory.json"));
    let context_mb = std::env::var("CORTEX_CONTEXT_MB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(DEFAULT_CONTEXT_MB);
    let context_budget = context_mb.saturating_mul(1024 * 1024);
    let endpoint = format!("{}/api/chat", host.trim_end_matches('/'));

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()?;

    let mut messages: Vec<Value> = vec![json!({
        "role": "system",
        "content": SYSTEM_PROMPT
    })];
    let history = load_history(&memory_path);
    messages.extend(history);
    trim_to_context_budget(&mut messages, context_budget);

    println!("Cortex Z chat");
    println!("Model: {model}");
    println!("Backend: {endpoint}");
    println!("Memory: {}", memory_path.display());
    println!("Conversation context budget: {context_mb} MiB (serialized message data)");
    println!("Restored {} messages.", messages.len() - 1);
    println!("Type /exit to quit, /clear to erase saved history.\n");

    loop {
        print!("you> ");
        io::stdout().flush()?;

        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break;
        }
        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/exit" || input == "/quit" {
            println!("Cortex Z: See you later.");
            break;
        }
        if input == "/clear" {
            messages.truncate(1);
            save_history(&memory_path, &[])?;
            println!("Cortex Z: Memory cleared.\n");
            continue;
        }

        messages.push(json!({"role": "user", "content": input}));
        trim_to_context_budget(&mut messages, context_budget);

        // A single oversized message cannot fit even after old history is removed.
        if messages.last().and_then(|message| message["role"].as_str()) != Some("user")
            || context_bytes(&messages) > context_budget
        {
            if messages.last().and_then(|message| message["role"].as_str()) == Some("user") {
                messages.pop();
            }
            eprintln!("That message is larger than Cortex Z's {context_mb} MiB context budget.");
            continue;
        }

        let payload = json!({
            "model": model,
            "messages": messages,
            "stream": false
        });

        let response = match client.post(&endpoint).json(&payload).send() {
            Ok(response) => response,
            Err(error) => {
                messages.pop();
                eprintln!("Cortex Z couldn't reach Ollama: {error}");
                eprintln!("Start Ollama and make sure the model is installed.\n");
                continue;
            }
        };

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            messages.pop();
            eprintln!("Model server returned {status}: {body}\n");
            continue;
        }

        let data: Value = match response.json() {
            Ok(data) => data,
            Err(error) => {
                messages.pop();
                eprintln!("Invalid response from model server: {error}\n");
                continue;
            }
        };

        let answer = data["message"]["content"].as_str().unwrap_or("").trim();
        if answer.is_empty() {
            messages.pop();
            eprintln!("The model returned an empty response.\n");
            continue;
        }

        println!("Cortex Z> {answer}\n");
        messages.push(json!({"role": "assistant", "content": answer}));

        // Enforce both the context-byte budget and a modest message-count ceiling.
        while messages.len() - 1 > MAX_HISTORY_MESSAGES {
            messages.remove(1);
        }
        trim_to_context_budget(&mut messages, context_budget);

        if let Err(error) = save_history(&memory_path, &messages[1..]) {
            eprintln!("Cortex Z: couldn't save memory: {error}");
        }
    }

    Ok(())
}
