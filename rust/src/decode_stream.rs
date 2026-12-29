//! Streaming boundaries for the decoder configurations whose committed
//! prefixes cannot change. All other decoders retain ordinary batch decode.

use super::{decode_ids, FfiError};
use std::sync::Arc;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::normalizers::replace::Replace;
use tokenizers::Tokenizer;

/// Resolve the policy once, on the actual parsed decoder. In particular, a
/// literal "<0x41>" in a ByteLevel vocabulary is ordinary text.
#[derive(Clone, Copy)]
pub(super) enum StreamKind {
    ByteLevel,
    ByteFallbackSequence,
    Unsupported,
}

impl StreamKind {
    pub(super) fn detect(tokenizer: &Tokenizer) -> Self {
        use DecoderWrapper::{ByteFallback, Fuse};
        match tokenizer.get_decoder() {
            Some(DecoderWrapper::ByteLevel(_)) => Self::ByteLevel,
            Some(DecoderWrapper::Sequence(sequence)) => match sequence.get_decoders() {
                [DecoderWrapper::Replace(replace), ByteFallback(_), Fuse(_)]
                    if Replace::new("▁", " ").is_ok_and(|marker| &marker == replace) =>
                {
                    Self::ByteFallbackSequence
                }
                _ => Self::Unsupported,
            },
            _ => Self::Unsupported,
        }
    }
}

enum Pending {
    Bytes(Vec<u8>),
    FallbackIds(Vec<u32>),
}

/// The Arc holds only the read-only tokenizer needed for decoding. A stream
/// outlives its creator without cloning a model or borrowing through the ABI.
pub(super) struct DecodeStream {
    tokenizer: Arc<Tokenizer>,
    skip_special_tokens: bool,
    pending: Option<Pending>,
}

impl DecodeStream {
    pub(super) fn new(
        tokenizer: Arc<Tokenizer>,
        kind: StreamKind,
        skip_special_tokens: bool,
    ) -> Result<Self, FfiError> {
        let pending = match kind {
            StreamKind::ByteLevel => Pending::Bytes(Vec::new()),
            StreamKind::ByteFallbackSequence => Pending::FallbackIds(Vec::new()),
            StreamKind::Unsupported => {
                return Err(FfiError::Unsupported(
                    "The configured Hugging Face decoder does not support streaming".into(),
                ));
            }
        };
        Ok(Self {
            tokenizer,
            skip_special_tokens,
            pending: Some(pending),
        })
    }

    pub(super) fn step(&mut self, ids: &[u32], is_final: bool) -> Result<String, FfiError> {
        // Finish and decoder failures are terminal. Never continue from a
        // partially consumed chunk after an error or a caught backend panic.
        let mut pending = self.pending.take().ok_or_else(|| {
            FfiError::InvalidArgument("The decode stream has already ended".into())
        })?;
        let text = match &mut pending {
            Pending::Bytes(bytes) => self.byte_level(bytes, ids, is_final),
            Pending::FallbackIds(buffer) => self.byte_fallback(buffer, ids, is_final)?,
        };
        if !is_final {
            self.pending = Some(pending);
        }
        Ok(text)
    }

    // Match Tokenizer::decode's ID lookup and added-vocabulary filtering.
    // Unknown IDs and skipped special tokens do not interrupt a byte run.
    fn visible_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id).filter(|token| {
            !self.skip_special_tokens
                || !self
                    .tokenizer
                    .get_added_vocabulary()
                    .is_special_token(token)
        })
    }

    fn byte_fallback(
        &self,
        pending: &mut Vec<u32>,
        ids: &[u32],
        is_final: bool,
    ) -> Result<String, FfiError> {
        // Only inspect new IDs. HF may replace *all* bytes of an invalid run,
        // even when an earlier prefix was valid UTF-8. The exact Replace step
        // recognized above cannot turn a non-byte token into a byte marker.
        let mut ready = 0;
        for &id in ids {
            if let Some(token) = self.visible_token(id) {
                pending.push(id);
                if !is_byte_marker(&token) {
                    ready = pending.len();
                }
            }
        }
        if is_final {
            ready = pending.len();
        }
        if ready == 0 {
            return Ok(String::new());
        }

        // Delegate Replace, ByteFallback, and Fuse in their configured order.
        let text = decode_ids(&self.tokenizer, &pending[..ready], self.skip_special_tokens)?;
        pending.drain(..ready);
        Ok(text)
    }

    fn byte_level(&self, bytes: &mut Vec<u8>, ids: &[u32], is_final: bool) -> String {
        for &id in ids {
            if let Some(token) = self.visible_token(id) {
                append_bytes(bytes, &token);
            }
        }

        // Only an incomplete final scalar can change on the next call. Retain
        // at most three bytes. A valid, literal U+FFFD is ready immediately.
        let ready = if is_final {
            bytes.len()
        } else {
            stable_prefix_len(bytes)
        };
        if ready == 0 {
            return String::new();
        }
        let tail = bytes.split_off(ready);
        let complete = std::mem::replace(bytes, tail);
        String::from_utf8(complete)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned())
    }
}

// Use the same six-byte marker syntax and radix parsing as HF ByteFallback.
fn is_byte_marker(token: &str) -> bool {
    token.len() == 6
        && token.starts_with("<0x")
        && token.ends_with('>')
        && u8::from_str_radix(&token[3..5], 16).is_ok()
}

// HF ByteLevel exposes the alphabet but keeps its reverse lookup private.
// Printable bytes retain their code points. The other bytes, in ascending
// order, are represented by consecutive code points starting at U+0100.
const fn byte_level_inverse() -> [Option<u8>; 512] {
    let mut table = [None; 512];
    let mut next = 256;
    let mut byte = 0;
    while byte <= 255 {
        let index = match byte {
            0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => byte,
            _ => {
                next += 1;
                next - 1
            }
        };
        table[index] = Some(byte as u8);
        byte += 1;
    }
    table
}

static BYTE_LEVEL_INVERSE: [Option<u8>; 512] = byte_level_inverse();

fn append_bytes(bytes: &mut Vec<u8>, token: &str) {
    let start = bytes.len();
    for ch in token.chars() {
        if let Some(&Some(byte)) = BYTE_LEVEL_INVERSE.get(ch as usize) {
            bytes.push(byte);
        } else {
            // Like HF, use the entire token's literal UTF-8 if even one
            // character falls outside the alphabet (e.g. an added token).
            bytes.truncate(start);
            bytes.extend_from_slice(token.as_bytes());
            return;
        }
    }
}

fn stable_prefix_len(bytes: &[u8]) -> usize {
    // A trailing continuation byte by itself is invalid. Retain it only
    // when a preceding lead byte makes the suffix a possible UTF-8 prefix.
    for start in (0..bytes.len()).rev().take(3) {
        if let Err(error) = std::str::from_utf8(&bytes[start..]) {
            if error.valid_up_to() == 0 && error.error_len().is_none() {
                return start;
            }
        }
    }
    bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenizerWrapper;
    use std::collections::HashMap;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    // Derive the test vocabulary from the upstream alphabet, then let the
    // upstream decoder independently check our reverse mapping and UTF-8 cuts.
    fn byte_tokenizer() -> TokenizerWrapper {
        let mut vocab = HashMap::<String, u32>::new();
        for ch in ByteLevel::alphabet() {
            let id = BYTE_LEVEL_INVERSE[ch as usize].unwrap();
            vocab.insert(ch.to_string(), id.into());
        }
        assert_eq!(vocab.len(), 256);
        TokenizerWrapper::byte_level_bpe_from_str(&serde_json::to_string(&vocab).unwrap(), "", "")
            .unwrap()
    }

    #[test]
    fn byte_level_agrees_for_every_pair_and_preserves_arbitrary_utf8() {
        let model = byte_tokenizer();
        let mut stream =
            DecodeStream::new(model.tokenizer.clone(), model.stream_kind, true).unwrap();
        let mut ids = Vec::new();
        for left in 0..256 {
            for right in 0..256 {
                ids.extend([left, right, 0]);
            }
        }
        // Include a valid scalar for each possible 2-, 3- and 4-byte lead,
        // including the special bounds for overlongs, surrogates and U+10FFFF.
        for scalar in (0..=0x10ffff).step_by(64) {
            if let Some(ch) = char::from_u32(scalar) {
                ids.extend(ch.encode_utf8(&mut [0; 4]).bytes().map(u32::from));
            }
        }
        let expected = model.decode(&ids, true).unwrap();
        let raw: Vec<u8> = ids.iter().map(|&id| id as u8).collect();
        assert_eq!(String::from_utf8_lossy(&raw), expected);
        let mut actual = String::new();
        for chunk in ids.chunks(7) {
            actual.push_str(&stream.step(chunk, false).unwrap());
            assert!(matches!(&stream.pending, Some(Pending::Bytes(b)) if b.len() <= 3));
        }
        actual.push_str(&stream.step(&[], true).unwrap());
        assert_eq!(actual, expected);
    }

    #[test]
    fn incomplete_utf8_is_distinct_from_invalid_and_literal_replacement() {
        let model = byte_tokenizer();
        for bytes in [
            &[0xed, 0xa0, 0x80][..],   // surrogate
            &[0xe0, 0x80, 0x80],       // overlong
            &[0xf4, 0x90, 0x80, 0x80], // out of range
            &[0xf0, 0x9f, 0x92, 0x41], // broken by ASCII
            &[0xf0, 0x9f, 0x92, 0xbb],
            &[0xef, 0xbf, 0xbd, 0xef, 0xbf],
            &[0xc2, 0xc2, 0x80],
        ] {
            for end in 0..=bytes.len() {
                let expected = model.decode(&bytes[..end], false).unwrap();
                let mut stream =
                    DecodeStream::new(model.tokenizer.clone(), model.stream_kind, false).unwrap();
                let mut text = String::new();
                for id in &bytes[..end] {
                    text.push_str(&stream.step(&[*id], false).unwrap());
                    assert!(expected.starts_with(&text));
                }
                text.push_str(&stream.step(&[], true).unwrap());
                assert_eq!(text, expected);
            }
        }
    }
}
