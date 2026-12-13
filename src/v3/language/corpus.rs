//! Streaming JSONL-to-token-corpus conversion for native language-model training.
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use super::tokenizer::{ByteTokenizer, BOS_ID, EOS_ID, VOCAB_SIZE};
const MAGIC: &[u8; 4] = b"CZTK";
const VERSION: u16 = 1;
#[derive(Debug, Default)]
pub struct CorpusStats { pub documents: u64, pub tokens: u64, pub output_bytes: u64 }

/// Read JSONL records with a string "text" field and write a compact binary
/// token stream. Conversion is streaming; the complete source need not fit RAM.
pub fn encode_jsonl<P: AsRef<Path>, Q: AsRef<Path>>(input_path: P, output_path: Q) -> Result<CorpusStats, String> {
    let input = File::open(input_path.as_ref()).map_err(|e| format!("could not open input corpus: {e}"))?;
    let output = File::create(output_path.as_ref()).map_err(|e| format!("could not create token corpus: {e}"))?;
    let mut reader = BufReader::new(input);
    let mut writer = std::io::BufWriter::new(output);
    let tokenizer = ByteTokenizer;
    writer.write_all(MAGIC).map_err(io_error)?;
    writer.write_all(&VERSION.to_le_bytes()).map_err(io_error)?;
    writer.write_all(&(VOCAB_SIZE as u16).to_le_bytes()).map_err(io_error)?;
    let mut stats = CorpusStats::default();
    let mut line = String::new();
    let mut line_number = 0_u64;
    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line).map_err(io_error)?;
        if bytes_read == 0 { break; }
        line_number += 1;
        if line.trim().is_empty() { continue; }
        let record: serde_json::Value = serde_json::from_str(&line)
            .map_err(|e| format!("invalid JSON on line {line_number}: {e}"))?;
        let text = record.get("text").and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("line {line_number} has no string \"text\" field"))?;
        writer.write_all(&BOS_ID.to_le_bytes()).map_err(io_error)?;
        for token in tokenizer.encode(text, false) {
            writer.write_all(&token.to_le_bytes()).map_err(io_error)?;
        }
        writer.write_all(&EOS_ID.to_le_bytes()).map_err(io_error)?;
        stats.documents += 1;
        stats.tokens += text.len() as u64 + 2;
    }
    writer.flush().map_err(io_error)?;
    stats.output_bytes = std::fs::metadata(output_path.as_ref()).map_err(io_error)?.len();
    Ok(stats)
}

/// Sequential reader; read_sequence never loads the entire corpus into memory.
pub struct TokenStream<R: Read> { reader: R, pub vocab_size: u16 }
impl TokenStream<BufReader<File>> {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("could not open token corpus: {e}"))?;
        Self::from_reader(BufReader::new(file))
    }
}
impl<R: Read> TokenStream<R> {
    pub fn from_reader(mut reader: R) -> Result<Self, String> {
        let mut header = [0_u8; 8];
        reader.read_exact(&mut header).map_err(|e| format!("invalid or truncated CZTK header: {e}"))?;
        if &header[0..4] != MAGIC { return Err("not a Cortex CZTK token corpus".into()); }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != VERSION { return Err(format!("unsupported CZTK version {version}")); }
        let vocab_size = u16::from_le_bytes([header[6], header[7]]);
        if usize::from(vocab_size) != VOCAB_SIZE { return Err(format!("unexpected vocabulary size {vocab_size}")); }
        Ok(Self { reader, vocab_size })
    }
    pub fn read_sequence(&mut self, max_tokens: usize) -> Result<Vec<u16>, String> {
        let mut tokens = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let mut bytes = [0_u8; 2];
            match self.reader.read_exact(&mut bytes) {
                Ok(()) => tokens.push(u16::from_le_bytes(bytes)),
                Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(error) => return Err(format!("could not read token stream: {error}")),
            }
        }
        Ok(tokens)
    }
}
fn io_error(error: std::io::Error) -> String { error.to_string() }
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn reads_header_and_token_sequences() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&(VOCAB_SIZE as u16).to_le_bytes());
        for token in [BOS_ID, 65, 66, EOS_ID] { bytes.extend_from_slice(&token.to_le_bytes()); }
        let mut stream = TokenStream::from_reader(Cursor::new(bytes)).unwrap();
        assert_eq!(stream.read_sequence(3).unwrap(), vec![BOS_ID, 65, 66]);
        assert_eq!(stream.read_sequence(3).unwrap(), vec![EOS_ID]);
        assert!(stream.read_sequence(3).unwrap().is_empty());
    }
}
