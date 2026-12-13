//! Reversible UTF-8 byte tokenizer used as Cortex Z's first native language tokenizer.
//! IDs 0..=255 represent raw bytes; 256 is BOS and 257 is EOS.
//! This is a baseline tokenizer, not a learned BPE vocabulary.
pub const BYTE_VOCAB_SIZE: usize = 256;
pub const BOS_ID: u16 = 256;
pub const EOS_ID: u16 = 257;
pub const VOCAB_SIZE: usize = 258;
#[derive(Clone, Copy, Debug, Default)]
pub struct ByteTokenizer;
impl ByteTokenizer {
    pub fn encode(&self, text: &str, add_boundaries: bool) -> Vec<u16> {
        let mut tokens = Vec::with_capacity(text.len() + if add_boundaries { 2 } else { 0 });
        if add_boundaries { tokens.push(BOS_ID); }
        tokens.extend(text.as_bytes().iter().map(|byte| u16::from(*byte)));
        if add_boundaries { tokens.push(EOS_ID); }
        tokens
    }
    pub fn decode(&self, tokens: &[u16]) -> Result<String, String> {
        let mut bytes = Vec::with_capacity(tokens.len());
        for &token in tokens {
            match token {
                0..=255 => bytes.push(token as u8),
                BOS_ID | EOS_ID => {},
                _ => return Err(format!("token ID {token} is outside the vocabulary")),
            }
        }
        String::from_utf8(bytes).map_err(|error| format!("decoded tokens are not valid UTF-8: {error}"))
    }
    pub fn vocab_size(&self) -> usize { VOCAB_SIZE }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trips_unicode_and_ascii() {
        let tokenizer = ByteTokenizer;
        let text = "Cortex Z — hello 🌍";
        let encoded = tokenizer.encode(text, true);
        assert_eq!(encoded.first(), Some(&BOS_ID));
        assert_eq!(encoded.last(), Some(&EOS_ID));
        assert_eq!(tokenizer.decode(&encoded).unwrap(), text);
    }
    #[test]
    fn rejects_unknown_token_ids() { assert!(ByteTokenizer.decode(&[999]).is_err()); }
}
