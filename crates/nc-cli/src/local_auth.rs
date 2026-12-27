//! Shared Bearer header contract for native clients of the trusted local daemon.
//!
//! Read only the process environment, never request JSON or caller-supplied
//! headers. A missing variable keeps unauthenticated local mode unchanged;
//! malformed credentials fail closed without quoting or logging their value.

pub(crate) const INVALID_KEY: &str = "NC_API_KEY must be 1..4096 visible ASCII characters";

pub(crate) fn authorization_header() -> Result<String, &'static str> {
    header_from(std::env::var("NC_API_KEY"))
}

fn header_from(key: Result<String, std::env::VarError>) -> Result<String, &'static str> {
    match key {
        Ok(key)
            if !key.is_empty()
                && key.len() <= 4096
                && key.bytes().all(|b| (33..=126).contains(&b)) =>
        {
            Ok(format!("Authorization: Bearer {key}\r\n"))
        }
        Err(std::env::VarError::NotPresent) => Ok(String::new()),
        _ => Err(INVALID_KEY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_ascii_bounds_and_missing_key() {
        assert_eq!(
            header_from(Err(std::env::VarError::NotPresent)),
            Ok(String::new())
        );
        let key: String = (33u8..=126).map(char::from).collect();
        for valid in ["!".to_owned(), key, "~".repeat(4096)] {
            assert_eq!(
                header_from(Ok(valid.clone())),
                Ok(format!("Authorization: Bearer {valid}\r\n"))
            );
        }
    }

    #[test]
    fn malformed_key_is_never_returned_or_silently_ignored() {
        for invalid in [
            "",
            "x y",
            "key\t",
            "key\r\nX-Injected: y",
            "\u{7f}",
            "\u{e9}",
            &"x".repeat(4097),
        ] {
            assert_eq!(header_from(Ok(invalid.to_owned())), Err(INVALID_KEY));
        }
        assert_eq!(
            header_from(Err(std::env::VarError::NotUnicode("private".into()))),
            Err(INVALID_KEY)
        );
    }
}
