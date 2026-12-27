//! Bounded post-validation of actual native model text; no constrained decoding,
//! schema-based output synthesis, or tool execution.
use nc_core::JsonValue;
use std::collections::{BTreeMap, BTreeSet};

const MAX_SCHEMA_DEPTH: usize = 8;
const MAX_SCHEMA_NODES: usize = 64;
const MAX_PROPERTIES: usize = 16;
const MAX_KEY_BYTES: usize = 128;
const MAX_ENUM: usize = 16;
const MAX_ENUM_STRING_BYTES: usize = 256;
const MAX_OUTPUT_BYTES: usize = 32 * 1024;
const MAX_INSTANCE_NODES: usize = 4096;
const MAX_INSTANCE_ARRAY: usize = 256;
const MAX_INSTANCE_OBJECT: usize = 64;

#[derive(Debug, Default)]
pub(super) enum ResponseFormat {
    #[default]
    Text,
    JsonObject,
    StrictSchema(Schema),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Scalar {
    String,
    Integer,
    Boolean,
    Null,
}
impl Scalar {
    fn accepts(self, v: &JsonValue) -> bool {
        matches!(
            (self, v),
            (Self::String, JsonValue::String(_))
                | (Self::Integer, JsonValue::Int(_))
                | (Self::Boolean, JsonValue::Bool(_))
                | (Self::Null, JsonValue::Null)
        )
    }
}

#[derive(Debug)]
pub(super) enum Schema {
    Object(BTreeMap<String, Schema>),
    Array(Box<Schema>),
    Scalar(Scalar, Vec<JsonValue>),
}

fn only(map: &BTreeMap<String, JsonValue>, allowed: &[&str]) -> bool {
    map.keys().all(|k| allowed.contains(&k.as_str()))
}
fn field<'a>(map: &'a BTreeMap<String, JsonValue>, k: &str) -> Option<&'a str> {
    map.get(k).and_then(JsonValue::as_str)
}

impl Schema {
    /// Shared strict-object schema parser for response validation and tool arguments.
    pub(super) fn parse_object(value: &JsonValue) -> Result<Self, &'static str> {
        let mut nodes = 0;
        let parsed = Self::parse(value, 1, &mut nodes)?;
        if !matches!(parsed, Self::Object(_)) {
            return Err("strict schema root must be an object");
        }
        Ok(parsed)
    }

    /// Shared bounded validation of actual typed argument values.
    pub(super) fn accepts_object(&self, value: &JsonValue) -> bool {
        let mut nodes = 0;
        matches!(value, JsonValue::Object(_))
            && bounded_instance(value, 1, &mut nodes)
            && self.accepts(value)
    }

    fn parse(value: &JsonValue, depth: usize, nodes: &mut usize) -> Result<Self, &'static str> {
        *nodes += 1;
        if depth > MAX_SCHEMA_DEPTH || *nodes > MAX_SCHEMA_NODES {
            return Err("structured schema depth or node budget exceeded");
        }
        let m = value.as_object().ok_or("schema node must be an object")?;
        match field(m, "type") {
            Some("object") => {
                if !only(
                    m,
                    &["type", "properties", "required", "additionalProperties"],
                ) || !matches!(m.get("additionalProperties"), Some(JsonValue::Bool(false)))
                {
                    return Err(
                        "strict object requires properties, all required keys and additionalProperties:false",
                    );
                }
                let props = m
                    .get("properties")
                    .and_then(JsonValue::as_object)
                    .filter(|p| p.len() <= MAX_PROPERTIES)
                    .ok_or("object properties missing or over limit")?;
                let required = m
                    .get("required")
                    .and_then(JsonValue::as_array)
                    .filter(|r| r.len() == props.len())
                    .ok_or("strict schema must require every property")?;
                let mut unique = BTreeSet::new();
                for item in required {
                    let k = item.as_str().ok_or("required keys must be strings")?;
                    if !props.contains_key(k) || !unique.insert(k) {
                        return Err("required keys must be unique and exactly match properties");
                    }
                }
                let mut parsed = BTreeMap::new();
                for (key, node) in props {
                    if key.len() > MAX_KEY_BYTES {
                        return Err("schema property name exceeds byte limit");
                    }
                    parsed.insert(key.clone(), Self::parse(node, depth + 1, nodes)?);
                }
                Ok(Self::Object(parsed))
            }
            Some("array") => {
                if !only(m, &["type", "items"]) {
                    return Err("unsupported array schema keyword");
                }
                let item = m.get("items").ok_or("array requires one items schema")?;
                Ok(Self::Array(Box::new(Self::parse(item, depth + 1, nodes)?)))
            }
            Some(kind @ ("string" | "integer" | "boolean" | "null")) => {
                if !only(m, &["type", "enum"]) {
                    return Err("unsupported scalar schema keyword");
                }
                let scalar = match kind {
                    "string" => Scalar::String,
                    "integer" => Scalar::Integer,
                    "boolean" => Scalar::Boolean,
                    _ => Scalar::Null,
                };
                let mut allowed = Vec::new();
                if let Some(enumeration) = m.get("enum") {
                    let items = enumeration
                        .as_array()
                        .filter(|a| !a.is_empty() && a.len() <= MAX_ENUM)
                        .ok_or("scalar enum missing or over limit")?;
                    for item in items {
                        if !scalar.accepts(item)
                            || item
                                .as_str()
                                .is_some_and(|s| s.len() > MAX_ENUM_STRING_BYTES)
                            || allowed.contains(item)
                        {
                            return Err("invalid or duplicate scalar enum member");
                        }
                        allowed.push(item.clone());
                    }
                }
                Ok(Self::Scalar(scalar, allowed))
            }
            _ => Err("unsupported schema type"),
        }
    }

    fn accepts(&self, value: &JsonValue) -> bool {
        match (self, value) {
            (Self::Object(fields), JsonValue::Object(actual)) => {
                fields.len() == actual.len()
                    && fields
                        .iter()
                        .all(|(k, s)| actual.get(k).is_some_and(|v| s.accepts(v)))
            }
            (Self::Array(item), JsonValue::Array(items)) => items.iter().all(|v| item.accepts(v)),
            (Self::Scalar(s, allowed), v) => {
                s.accepts(v) && (allowed.is_empty() || allowed.contains(v))
            }
            _ => false,
        }
    }
}

fn bounded_instance(value: &JsonValue, depth: usize, nodes: &mut usize) -> bool {
    *nodes += 1;
    if depth > MAX_SCHEMA_DEPTH + 1 || *nodes > MAX_INSTANCE_NODES {
        return false;
    }
    match value {
        JsonValue::Object(m) => {
            m.len() <= MAX_INSTANCE_OBJECT
                && m.iter()
                    .all(|(k, v)| k.len() <= MAX_KEY_BYTES && bounded_instance(v, depth + 1, nodes))
        }
        JsonValue::Array(a) => {
            a.len() <= MAX_INSTANCE_ARRAY && a.iter().all(|v| bounded_instance(v, depth + 1, nodes))
        }
        _ => true,
    }
}

impl ResponseFormat {
    pub(super) fn parse(value: Option<&JsonValue>) -> Result<Self, &'static str> {
        let Some(value) = value.filter(|v| !matches!(v, JsonValue::Null)) else {
            return Ok(Self::Text);
        };
        let m = value
            .as_object()
            .ok_or("response_format must be an object")?;
        match field(m, "type") {
            Some("text") if m.len() == 1 => Ok(Self::Text),
            Some("json_object") if m.len() == 1 => Ok(Self::JsonObject),
            Some("json_schema") if only(m, &["type", "json_schema"]) => {
                let schema = m
                    .get("json_schema")
                    .and_then(JsonValue::as_object)
                    .ok_or("json_schema must be an object")?;
                if !only(schema, &["name", "strict", "schema"])
                    || !matches!(schema.get("strict"), Some(JsonValue::Bool(true)))
                {
                    return Err("only strict:true bounded JSON schema validation is supported");
                }
                let name = field(schema, "name").filter(|s| {
                    (1..=64).contains(&s.len())
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                });
                if name.is_none() {
                    return Err("invalid json_schema name");
                }
                let s = schema.get("schema").ok_or("json_schema.schema required")?;
                Ok(Self::StrictSchema(Schema::parse_object(s)?))
            }
            _ => Err("unsupported response_format"),
        }
    }

    #[must_use]
    pub(super) const fn structured(&self) -> bool {
        !matches!(self, Self::Text)
    }

    /// The entire original generated content is checked without stripping code
    /// fences, extracting substrings, inserting defaults, rewriting, repairing
    /// or replacing output. Integer-only exact JSON parser rejects duplicates,
    /// rounded numbers and trailing text. No raw invalid output sent to client.
    pub(super) fn accepts(&self, generated: &str) -> bool {
        if matches!(self, Self::Text) {
            return true;
        }
        if generated.len() > MAX_OUTPUT_BYTES {
            return false;
        }
        let Ok(value) = JsonValue::parse_integral_unique(generated) else {
            return false;
        };
        let mut nodes = 0;
        if !matches!(value, JsonValue::Object(_)) || !bounded_instance(&value, 1, &mut nodes) {
            return false;
        }
        match self {
            Self::Text | Self::JsonObject => true,
            Self::StrictSchema(s) => s.accepts(&value),
        }
    }
}

/// A normal chat request is parsed first by the ordinary native JSON parser.
/// To independently detect decoded duplicate names without disallowing the
/// existing decimal/exponent sampling numbers, normalize *only* number lexemes
/// outside JSON strings to zero and feed that second representation to the
/// existing integral-unique parser. Never use normalized values for generation
/// or schema semantics. Input must already be a syntactically valid JSON body.
pub(super) fn unique_request_names(valid_json: &str) -> bool {
    let source = valid_json.as_bytes();
    let mut normalized = Vec::with_capacity(source.len());
    let mut i = 0;
    let mut quoted = false;
    let mut escaped = false;
    while i < source.len() {
        let byte = source[i];
        if quoted {
            normalized.push(byte);
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                quoted = false;
            }
        } else if byte == b'"' {
            quoted = true;
            normalized.push(byte);
        } else if byte == b'-' || byte.is_ascii_digit() {
            normalized.push(b'0');
            i += 1;
            while i < source.len()
                && (source[i].is_ascii_digit()
                    || matches!(source[i], b'.' | b'e' | b'E' | b'+' | b'-'))
            {
                i += 1;
            }
            continue;
        } else {
            normalized.push(byte);
        }
        i += 1;
    }
    std::str::from_utf8(&normalized).is_ok_and(|s| JsonValue::parse_integral_unique(s).is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn format(s: &str) -> Result<ResponseFormat, &'static str> {
        ResponseFormat::parse(Some(&JsonValue::parse(s).unwrap()))
    }

    #[test]
    fn exact_json_object_and_nested_bounded_schema_validation() {
        let object = format(r#"{"type":"json_object"}"#).unwrap();
        assert!(object.accepts(" \n {\"n\":9223372036854775807,\"arr\":[true,null]} \n"));
        for bad in [
            "[]",
            "true",
            "\x60\x60\x60json\n{}\n\x60\x60\x60",
            "{} trailing",
            r#"{"x":1,"\u0078":2}"#,
            r#"{"x":1.0}"#,
            r#"{"x":1e0}"#,
            r#"{"x":9223372036854775808}"#,
            "{\"x\":",
        ] {
            assert!(!object.accepts(bad), "{bad}");
        }
        assert!(!object.accepts(&" ".repeat(MAX_OUTPUT_BYTES + 1)));
        assert!(!object.accepts(&format!(
            "{{\"x\":[{}]}}",
            vec!["0"; MAX_INSTANCE_ARRAY + 1].join(",")
        )));
        let schema = format(r#"{"type":"json_schema","json_schema":{"name":"task","strict":true,
            "schema":{"type":"object","properties":{
                "rows":{"type":"array","items":{"type":"object","properties":{
                    "label":{"type":"string","enum":["yes","no"]},"count":{"type":"integer"},"active":{"type":"boolean"}},"required":["label","count","active"],"additionalProperties":false}},
                "none":{"type":"null"}},
                "required":["rows","none"],"additionalProperties":false}}}"#).unwrap();
        assert!(
            schema.accepts(r#"{"rows":[{"label":"yes","count":-7,"active":true}],"none":null}"#)
        );
        assert!(schema.accepts(r#"{"rows":[],"none":null}"#));
        for bad in [
            r#"{"rows":[{"label":"maybe","count":-7,"active":true}],"none":null}"#,
            r#"{"rows":[{"label":"yes","count":"7","active":true}],"none":null}"#,
            r#"{"rows":[{"label":"yes","count":7}],"none":null}"#,
            r#"{"rows":[],"none":null,"extra":1}"#,
            r#"{"rows":[]}"#,
            r#"{"rows":[],"none":false}"#,
        ] {
            assert!(!schema.accepts(bad), "{bad}");
        }
    }

    #[test]
    fn schema_keywords_bounds_and_shape_fail_closed() {
        for node in [
            r#"{"type":"number"}"#,
            r#"{"type":["string","null"]}"#,
            r#"{"type":"object","properties":{},"required":[]}"#,
            r#"{"type":"object","properties":{"x":{"type":"string"}},"required":[],"additionalProperties":false}"#,
            r#"{"type":"object","properties":{"x":{"type":"string","pattern":"x"}},"required":["x"],"additionalProperties":false}"#,
            r#"{"type":"object","properties":{"x":{"type":"integer","enum":[1,1]}},"required":["x"],"additionalProperties":false}"#,
            r#"{"type":"object","properties":{"x":{"$ref":"https://external.invalid"}},"required":["x"],"additionalProperties":false}"#,
        ] {
            let outer = format!(
                r#"{{"type":"json_schema","json_schema":{{"name":"x","strict":true,"schema":{node}}}}}"#
            );
            assert!(format(&outer).is_err(), "{node}");
        }
        assert!(
            format(
                r#"{"type":"json_schema","json_schema":{"name":"x","strict":false,"schema":{}}}"#
            )
            .is_err()
        );
        assert!(format(r#"{"type":"json_object","extra":true}"#).is_err());
        let mut deep = r#"{"type":"integer"}"#.to_owned();
        for _ in 0..MAX_SCHEMA_DEPTH {
            deep = format!(r#"{{"type":"array","items":{deep}}}"#);
        }
        let outer = format!(
            r#"{{"type":"json_schema","json_schema":{{"name":"x","strict":true,"schema":{{"type":"object","properties":{{"x":{deep}}},"required":["x"],"additionalProperties":false}}}}}}"#
        );
        assert!(format(&outer).is_err());
    }

    #[test]
    fn unique_names_scan_preserves_numbers_in_actual_chat_parser() {
        for valid in [
            r#"{"temperature":0.75,"top_p":7e-1,"text":"-9.2e+3","nested":{"x":-3}}"#,
            r#"{"s":"escaped quote \" and \\ then 1","n":1.00}"#,
        ] {
            assert!(JsonValue::parse(valid).is_ok());
            assert!(unique_request_names(valid));
        }
        for duplicate in [
            r#"{"temperature":0.1,"temperature":0.2}"#,
            r#"{"response_format":{"type":"json_object"},"\u0072esponse_format":{"type":"text"}}"#,
            r#"{"temperature":0.5,"response_format":{"type":"json_schema","json_schema":{"strict":true,"strict":false}}}"#,
        ] {
            assert!(JsonValue::parse(duplicate).is_ok());
            assert!(!unique_request_names(duplicate));
        }
    }
}
