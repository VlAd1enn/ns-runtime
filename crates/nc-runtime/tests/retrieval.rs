use nc_runtime::retrieval::{LocalMemory, MAX_HITS, MAX_QUERY_BYTES, MAX_RECORD_BYTES};
use std::io::ErrorKind;

#[test]
fn retrieval_is_case_insensitive_and_ties_are_stable() {
    let mut store = LocalMemory::default();
    store.insert(8, "one ОДИН two").unwrap();
    store.insert(1, "один один один").unwrap();
    store.insert(3, "TWO").unwrap();
    let hits = store.search("ОДИН, two! two", 4).unwrap();
    assert_eq!(
        hits.iter()
            .map(|h| (h.id, h.matched_terms))
            .collect::<Vec<_>>(),
        [(8, 2), (1, 1), (3, 1)]
    );
    assert!(store.search("---", 3).unwrap().is_empty());
    assert!(store.search("a", MAX_HITS + 1).is_err());
    assert!(store.search(&"x".repeat(MAX_QUERY_BYTES + 1), 1).is_err());
}

#[test]
fn snapshots_are_deterministic_and_reject_bad_frames() {
    let mut s = LocalMemory::default();
    s.insert(5, "world").unwrap();
    s.insert(3, "hello").unwrap();
    let mut bytes = Vec::new();
    s.write_to(&mut bytes).unwrap();
    let copy = LocalMemory::read_from(bytes.as_slice()).unwrap();
    let mut again = Vec::new();
    copy.write_to(&mut again).unwrap();
    assert_eq!(again, bytes);
    assert_eq!(copy.text_bytes(), 10);
    for end in 0..bytes.len() {
        assert!(LocalMemory::read_from(&bytes[..end]).is_err());
    }
    let mut bad = bytes.clone();
    bad.push(0);
    assert!(LocalMemory::read_from(bad.as_slice()).is_err());
    let mut bad = bytes.clone();
    bad[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(LocalMemory::read_from(bad.as_slice()).is_err());
    let mut bad = bytes.clone();
    bad[24] = 0xff;
    assert!(LocalMemory::read_from(bad.as_slice()).is_err());
    let mut bad = bytes;
    bad[29..37].copy_from_slice(&3_u64.to_le_bytes());
    assert!(LocalMemory::read_from(bad.as_slice()).is_err());
}

#[test]
fn failed_operations_do_not_replace_records_or_snapshots() {
    let mut s = LocalMemory::default();
    s.insert(7, "hello").unwrap();
    assert!(s.insert(7, "overwrite").is_err());
    assert!(s.insert(8, &"x".repeat(MAX_RECORD_BYTES + 1)).is_err());
    assert_eq!(s.text_bytes(), 5);
    let path = std::env::temp_dir().join(format!(
        "nc-memory-test-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    s.save_new(&path).unwrap();
    s.remove(7).unwrap();
    assert!(s.is_empty());
    assert_eq!(
        s.save_new(&path).unwrap_err().kind(),
        ErrorKind::AlreadyExists
    );
    let copy = LocalMemory::load(&path).unwrap();
    assert_eq!(copy.search("HELLO", 1).unwrap()[0].id, 7);
    std::fs::remove_file(path).unwrap();
}
