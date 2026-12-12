use reqwest::blocking::Client;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::thread;
use std::time::Duration;

fn html_to_text(html: &str) -> String {
    let mut output = String::with_capacity(html.len());
    let mut inside_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => inside_tag = true,
            '>' => {
                inside_tag = false;
                output.push(' ');
            }
            _ if !inside_tag => output.push(ch),
            _ => {}
        }
    }

    output
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&nbsp;", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Streams public Stack Overflow questions through the Stack Exchange API into JSONL.
/// Every record retains its post URL and API-reported content license for attribution.
pub fn stream_questions(
    output_path: &str,
    max_megabytes: u64,
    max_questions: Option<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    if max_megabytes == 0 {
        return Err("maximum size must be greater than zero".into());
    }

    let path = Path::new(output_path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let existing = if path.exists() { fs::metadata(path)?.len() } else { 0 };
    let budget = max_megabytes.saturating_mul(1024 * 1024);
    if existing >= budget {
        println!("Stack Overflow output already reached the {max_megabytes} MiB limit.");
        return Ok(());
    }

    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let mut writer = BufWriter::new(file);
    let client = Client::builder()
        .user_agent("CortexZ/0.1 (research corpus collector)")
        .timeout(Duration::from_secs(40))
        .build()?;

    let mut page = 1_u64;
    let mut written = 0_u64;
    let mut total_bytes = existing;

    println!("Streaming Stack Overflow questions into {output_path}");
    println!("Disk budget: {max_megabytes} MiB; existing file: {existing} bytes");

    while total_bytes < budget && max_questions.map_or(true, |limit| written < limit) {
        let response = client
            .get("https://api.stackexchange.com/2.3/questions")
            .query(&[
                ("site", "stackoverflow"),
                ("pagesize", "100"),
                ("page", &page.to_string()),
                ("order", "desc"),
                ("sort", "votes"),
                ("filter", "withbody"),
            ])
            .send()?;

        if !response.status().is_success() {
            return Err(format!("Stack Exchange API returned {}", response.status()).into());
        }

        let payload: Value = response.json()?;
        if let Some(error) = payload.get("error_message").and_then(Value::as_str) {
            return Err(format!("Stack Exchange API error: {error}").into());
        }

        let items = payload.get("items").and_then(Value::as_array).ok_or("API response had no items array")?;
        if items.is_empty() {
            println!("No more Stack Overflow questions returned.");
            break;
        }

        for item in items {
            if max_questions.is_some_and(|limit| written >= limit) || total_bytes >= budget {
                break;
            }

            let title = item.get("title").and_then(Value::as_str).unwrap_or("");
            let body_html = item.get("body").and_then(Value::as_str).unwrap_or("");
            let body = html_to_text(body_html);
            let link = item.get("link").and_then(Value::as_str).unwrap_or("");
            let license = item.get("content_license").and_then(Value::as_str).unwrap_or("license not reported by API");

            if title.is_empty() || body.len() < 100 || link.is_empty() || license == "license not reported by API" {
                continue;
            }

            let tags = item.get("tags").cloned().unwrap_or_else(|| json!([]));
            let record = json!({
                "title": title,
                "url": link,
                "source": "Stack Overflow",
                "content_license": license,
                "score": item.get("score").and_then(Value::as_i64).unwrap_or(0),
                "tags": tags,
                "text": body
            });

            let mut line = serde_json::to_vec(&record)?;
            line.push(b'\n');
            if total_bytes.saturating_add(line.len() as u64) > budget {
                break;
            }
            writer.write_all(&line)?;
            writer.flush()?;
            total_bytes += line.len() as u64;
            written += 1;
        }

        if page % 5 == 0 {
            println!("Saved {written} questions | {:.2} MiB / {max_megabytes} MiB",
                total_bytes as f64 / (1024.0 * 1024.0));
        }

        if !payload.get("has_more").and_then(Value::as_bool).unwrap_or(false) {
            break;
        }

        page += 1;
        // Respect the public API's throttling guidance; back off when a quota wait is supplied.
        let wait = payload.get("quota_remaining").and_then(Value::as_u64)
            .map(|remaining| if remaining < 100 { 3 } else { 1 }).unwrap_or(2);
        thread::sleep(Duration::from_secs(wait));
    }

    writer.flush()?;
    println!("Stack Overflow stream finished: {written} questions, {total_bytes} total bytes.");
    println!("Keep post URLs and each API-reported license; comply with Stack Overflow attribution and share-alike requirements.");
    Ok(())
}
