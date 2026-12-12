use reqwest::blocking::Client;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::thread;
use std::time::Duration;

/// Streams random English Wikipedia articles into a JSONL corpus.
///
/// Each line contains title, canonical URL, source, license, and plain-text extract.
/// The output is append-only so an interrupted run can be resumed safely.
pub fn stream_random_articles(
    output_path: &str,
    max_megabytes: u64,
    max_articles: Option<u64>,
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

    let existing_bytes = if path.exists() { fs::metadata(path)?.len() } else { 0 };
    let max_bytes = max_megabytes.saturating_mul(1024 * 1024);
    if existing_bytes >= max_bytes {
        println!("Wikipedia stream already reached the {max_megabytes} MiB limit.");
        return Ok(());
    }

    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let mut writer = BufWriter::new(file);
    let client = Client::builder()
        .user_agent("CortexZ/0.1 (educational research; contact: project maintainers)")
        .timeout(Duration::from_secs(30))
        .build()?;

    let endpoint = "https://en.wikipedia.org/w/api.php";
    let mut seen = HashSet::<String>::new();
    let mut written = 0_u64;
    let mut total_bytes = existing_bytes;

    println!("Streaming English Wikipedia into {output_path}");
    println!("Disk budget: {max_megabytes} MiB; existing file: {existing_bytes} bytes");

    while total_bytes < max_bytes && max_articles.map_or(true, |limit| written < limit) {
        let response = client
            .get(endpoint)
            .query(&[
                ("action", "query"),
                ("format", "json"),
                ("formatversion", "2"),
                ("generator", "random"),
                ("grnnamespace", "0"),
                ("grnlimit", "1"),
                ("prop", "extracts|info"),
                ("explaintext", "1"),
                ("exsectionformat", "plain"),
                ("inprop", "url"),
            ])
            .send();

        let response = match response {
            Ok(response) if response.status().is_success() => response,
            Ok(response) => {
                eprintln!("Wikipedia returned {}; retrying shortly", response.status());
                thread::sleep(Duration::from_secs(3));
                continue;
            }
            Err(error) => {
                eprintln!("Wikipedia request failed: {error}; retrying shortly");
                thread::sleep(Duration::from_secs(3));
                continue;
            }
        };

        let payload: Value = match response.json() {
            Ok(value) => value,
            Err(error) => {
                eprintln!("Could not parse Wikipedia response: {error}");
                thread::sleep(Duration::from_secs(2));
                continue;
            }
        };

        let Some(pages) = payload.get("query").and_then(|q| q.get("pages")).and_then(Value::as_array) else {
            eprintln!("Wikipedia response did not contain pages; retrying.");
            thread::sleep(Duration::from_secs(2));
            continue;
        };

        let Some(page) = pages.first() else {
            thread::sleep(Duration::from_secs(1));
            continue;
        };

        let title = page.get("title").and_then(Value::as_str).unwrap_or("");
        let extract = page.get("extract").and_then(Value::as_str).unwrap_or("").trim();
        let url = page.get("fullurl").and_then(Value::as_str).unwrap_or("");

        if title.is_empty() || extract.len() < 200 || !seen.insert(title.to_owned()) {
            thread::sleep(Duration::from_millis(250));
            continue;
        }

        let record = json!({
            "title": title,
            "url": url,
            "source": "English Wikipedia",
            "license": "CC BY-SA 4.0; see https://en.wikipedia.org/wiki/Wikipedia:Copyrights",
            "text": extract
        });
        let mut line = serde_json::to_vec(&record)?;
        line.push(b'\n');

        if total_bytes.saturating_add(line.len() as u64) > max_bytes {
            println!("Next article would exceed the configured disk budget; stopping.");
            break;
        }

        writer.write_all(&line)?;
        writer.flush()?;
        total_bytes += line.len() as u64;
        written += 1;

        if written % 25 == 0 || written == 1 {
            println!("Saved {written} new articles | {:.2} MiB / {max_megabytes} MiB",
                total_bytes as f64 / (1024.0 * 1024.0));
        }

        // Be polite to Wikimedia's public API.
        thread::sleep(Duration::from_millis(500));
    }

    writer.flush()?;
    println!("Wikipedia stream finished: {written} new articles, {total_bytes} total bytes.");
    println!("Remember to retain attribution and comply with the applicable share-alike license.");
    Ok(())
}
