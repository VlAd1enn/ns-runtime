//! Strict RFC-8259 JSON parser (`no_std + alloc` compatible, zero external dependencies).
//!
//! Supports full Unicode `\uXXXX` and UTF-16 surrogate pair decoding, exact integer and
//! floating-point parsing, depth limiting against stack overflow attacks, and clean
//! byte-offset error diagnostics. Shared across SafeTensors, HF `config.json`, `tokenizer.json`,
//! `generation_config.json`, and `ns-server`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// Maximum nesting depth to prevent stack exhaustion on malicious JSON payloads.
const MAX_JSON_DEPTH: usize = 128;

/// Parsed JSON value tree.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

/// Structured JSON parse error with byte position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub offset: usize,
    pub message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.offset, self.message)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for JsonError {}

impl JsonValue {
    /// Parses a complete UTF-8 JSON document.
    pub fn parse(input: &str) -> Result<Self, JsonError> {
        Self::parse_with_policy(input, NumberAndKeyPolicy::Default)
    }

    /// Strict subset for exact answer comparisons: object names must be
    /// unique after decoding escapes, and every number must use an integer
    /// lexeme representable as i64. Never falls back to rounded floats.
    /// The ordinary JSON parser is not affected by this opt-in policy.
    pub fn parse_integral_unique(input: &str) -> Result<Self, JsonError> {
        Self::parse_with_policy(input, NumberAndKeyPolicy::IntegralUnique)
    }

    fn parse_with_policy(input: &str, policy: NumberAndKeyPolicy) -> Result<Self, JsonError> {
        let mut p = Parser {
            src: input,
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
            policy,
        };
        p.skip_ws();
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(p.err("unexpected trailing characters after JSON value"));
        }
        Ok(val)
    }

    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Float(f)
                // The positive upper bound rounds to 2^63 as f64; it is exclusive.
                if f.is_finite()
                    && *f >= (i64::MIN as f64)
                    && *f < (i64::MAX as f64)
                    && ((*f as i64) as f64) == *f =>
            {
                Some(*f as i64)
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            // The positive upper bound rounds to 2^64 as f64; reject fractions.
            Self::Float(f)
                if f.is_finite()
                    && *f >= 0.0
                    && *f < (u64::MAX as f64)
                    && ((*f as u64) as f64) == *f =>
            {
                Some(*f as u64)
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|v| v as f32)
    }

    /// Object field lookup shortcut.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumberAndKeyPolicy {
    Default,
    IntegralUnique,
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    policy: NumberAndKeyPolicy,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: impl Into<String>) -> JsonError {
        JsonError {
            offset: self.pos,
            message: msg.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(self.err(format!("unexpected character '{}'", other as char))),
            None => Err(self.err("unexpected end of JSON input")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err(format!(
                "expected '{}'",
                core::str::from_utf8(lit).unwrap_or("")
            )))
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, JsonError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(self.err("JSON nesting depth exceeded"));
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, JsonError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(self.err("JSON nesting depth exceeded"));
        }
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key, val).is_some() && self.policy == NumberAndKeyPolicy::IntegralUnique {
                return Err(self.err("duplicate object name in integral JSON"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in JSON object")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let digits = self.bytes[self.pos..]
            .get(..4)
            .ok_or_else(|| self.err("truncated \\uXXXX escape"))?;
        let mut code = 0u16;
        for &digit in digits {
            let nibble = match digit {
                b'0'..=b'9' => digit - b'0',
                b'A'..=b'F' => digit - b'A' + 10,
                b'a'..=b'f' => digit - b'a' + 10,
                _ => return Err(self.err("expected four ASCII hex digits in Unicode escape")),
            };
            code = (code << 4) | u16::from(nibble);
        }
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        let mut plain_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.src[plain_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                out.push_str(&self.src[plain_start..self.pos]);
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| self.err("unterminated escape sequence"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: must be followed by \uXXXX low surrogate
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(self.err("unpaired UTF-16 high surrogate"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid UTF-16 low surrogate"));
                            }
                            let cp = 0x10000
                                + ((u32::from(code - 0xD800) << 10) | u32::from(low - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.err("invalid Unicode scalar value"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unexpected UTF-16 low surrogate"));
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("invalid Unicode codepoint"))?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(self.err(format!("invalid escape '\\{}'", other as char)));
                    }
                }
                plain_start = self.pos;
            } else if b < 0x20 {
                return Err(self.err("unescaped control character in JSON string"));
            } else {
                self.pos += 1;
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid JSON number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        if !is_float && let Ok(i) = raw.parse::<i64>() {
            return Ok(JsonValue::Int(i));
        }
        if self.policy == NumberAndKeyPolicy::IntegralUnique {
            return Err(self.err("expected integer lexeme within i64 range"));
        }
        let f = raw
            .parse::<f64>()
            .map_err(|_| self.err(format!("invalid float '{raw}'")))?;
        if !f.is_finite() {
            return Err(self.err("non-finite JSON number".to_string()));
        }
        Ok(JsonValue::Float(f))
    }
}

/// Escapes a string safely for JSON serialization.
#[must_use]
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use core::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_unicode_surrogates_numbers_and_nested_objects() {
        let raw = r#"{
            "greeting": "\u041f\u0440\u0438\u0432\u0435\u0442 \uD83E\uDD80",
            "temp": 0.35,
            "neg": -42,
            "exp": 1e-6,
            "arr": [true, false, null, "ok"]
        }"#;
        let v = JsonValue::parse(raw).unwrap();
        assert_eq!(v.get("greeting").unwrap().as_str().unwrap(), "Привет 🦀");
        assert!((v.get("temp").unwrap().as_f32().unwrap() - 0.35).abs() < 1e-6);
        assert_eq!(v.get("neg").unwrap().as_i64().unwrap(), -42);
        assert!((v.get("exp").unwrap().as_f64().unwrap() - 1e-6).abs() < 1e-12);
        assert_eq!(v.get("arr").unwrap().as_array().unwrap().len(), 4);
    }

    #[test]
    fn rejects_malformed_and_overly_deep_json() {
        assert!(JsonValue::parse("{bad}").is_err());
        assert!(JsonValue::parse(r#""\uD800""#).is_err());
        let deep = "[".repeat(200) + &"]".repeat(200);
        assert!(JsonValue::parse(&deep).is_err());
    }
}
