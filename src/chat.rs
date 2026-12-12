use serde_json::{json, Value};
use std::io::{self, Write};

/// Interactive text chat backed by a local Ollama model.
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let host = std::env::var("CORTEX_OLLAMA_URL")
        .unwrap_or_else(|_| "http://localhost:11434".to_string());
    let model = std::env::var("CORTEX_MODEL")
        .unwrap_or_else(|_| "qwen2.5:7b".to_string());
    let endpoint = format!("{}/api/chat", host.trim_end_matches('/'));

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()?;

    let mut messages: Vec<Value> = vec![json!({
        "role": "system",
        "content": "You are Cortex Z, a helpful, curious AI assistant. Be clear and honest. You are running as a local model."
    })];

    println!("Cortex Z chat");
    println!("Model: {model}");
    println!("Backend: {endpoint}");
    println!("Type /exit to quit, /clear to reset conversation.\n");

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
            println!("Cortex Z: Conversation cleared.\n");
            continue;
        }

        messages.push(json!({"role": "user", "content": input}));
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
    }

    Ok(())
}
