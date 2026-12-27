use ns_runtime::retrieval::{
    LocalMemory, MAX_INDEX_POSTINGS, MAX_METADATA_FIELD_BYTES, MAX_QUERY_BYTES, MemoryFilter,
    MemoryMetadata, MemoryScope,
};

fn scope(project: &str, session: &str) -> MemoryScope {
    MemoryScope {
        project: project.into(),
        session: session.into(),
    }
}

fn metadata(project: &str, session: &str, kind: &str, revision: &str) -> MemoryMetadata {
    MemoryMetadata {
        scope: scope(project, session),
        kind: Some(kind.into()),
        source: Some("example.rs".into()),
        revision: Some(revision.into()),
    }
}

fn selected(project: &str, session: &str) -> MemoryFilter {
    MemoryFilter {
        scope: Some(scope(project, session)),
        ..MemoryFilter::default()
    }
}

#[test]
fn positive_idf_and_length_normalization_match_independent_formula() {
    let mut m = LocalMemory::default();
    m.insert(9, "rust").unwrap();
    m.insert(2, "rust rust rust padding").unwrap();
    m.insert(8, "python").unwrap();
    m.insert(1, "rust").unwrap();
    assert_eq!(
        m.search("rust", 4)
            .unwrap()
            .iter()
            .map(|h| h.id)
            .collect::<Vec<_>>(),
        [1, 2, 9]
    );
    m.enable_bm25(MemoryFilter::default()).unwrap();
    let hits = m.search_bm25("RUST rust", 4).unwrap();
    // N=4, df=3, avgdl=(1+4+1+1)/4=1.75.
    let idf = (1_f64 + 1.5 / 3.5).ln();
    for h in &hits {
        let (tf, dl) = if h.id == 2 {
            (3_f64, 4_f64)
        } else {
            (1_f64, 1_f64)
        };
        let expected = idf * tf * (1_f64 + 1.2) / (tf + 1.2 * ((1.0 - 0.75) + 0.75 * dl / 1.75));
        assert!((h.score - expected).abs() < 1e-14);
        assert_eq!(h.matched_terms, 1);
    }
    assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), [2, 1, 9]);
    assert!(m.search_bm25("---", 3).unwrap().is_empty());
    assert!(m.search_bm25("rust", 0).unwrap().is_empty());
    assert!(m.search_bm25(&"x".repeat(MAX_QUERY_BYTES + 1), 1).is_err());
    m.use_lexical();
    assert_eq!(m.search("rust", 1).unwrap()[0].id, 1);
    assert!(m.search_bm25("rust", 1).is_err());
}

#[test]
fn isolated_scope_and_filtered_statistics_incrementally_invalidate() {
    let mut m = LocalMemory::default();
    m.insert(1, "rust public").unwrap();
    m.insert_scoped(2, "rust rust", metadata("A", "s1", "code", "1"))
        .unwrap();
    m.insert_scoped(3, "rust text padding", metadata("A", "s1", "note", "1"))
        .unwrap();
    m.insert_scoped(4, "rust private", metadata("A", "s2", "code", "1"))
        .unwrap();
    m.insert_scoped(5, "rust rust", metadata("B", "s1", "code", "1"))
        .unwrap();
    assert_eq!(m.inspect().map(|r| r.id).collect::<Vec<_>>(), [1]);
    let filter = MemoryFilter {
        kind: Some("code".into()),
        source: Some("example.rs".into()),
        revision: Some("1".into()),
        ..selected("A", "s1")
    };
    m.enable_bm25(filter.clone()).unwrap();
    assert_eq!(m.inspect().map(|r| r.id).collect::<Vec<_>>(), [2]);
    assert_eq!(m.search("rust", 4).unwrap()[0].id, 2);
    let initial = m.search_bm25("rust", 1).unwrap()[0].score;
    for id in 10..110 {
        m.insert_scoped(
            id,
            "rust rust rust rust rust rust",
            metadata("B", "s1", "code", "1"),
        )
        .unwrap();
    }
    assert_eq!(
        m.search_bm25("rust", 1).unwrap()[0].score.to_bits(),
        initial.to_bits()
    );
    m.replace(2, "obsolete", Some(metadata("A", "s1", "code", "2")))
        .unwrap();
    assert!(m.search("rust", 8).unwrap().is_empty());
    assert!(m.search("obsolete", 8).unwrap().is_empty());
    m.insert_scoped(121, "rust kernel", metadata("A", "s1", "code", "1"))
        .unwrap();
    assert_eq!(m.search("rust", 8).unwrap()[0].id, 121);
    m.replace(121, "kernel", Some(metadata("A", "s1", "code", "1")))
        .unwrap();
    assert!(m.search("rust", 8).unwrap().is_empty());
    assert_eq!(m.search("kernel", 8).unwrap()[0].id, 121);
    let old = m.remove(121).unwrap();
    assert_eq!(old, "kernel");
    assert!(m.inspect().next().is_none());
    m.enable_bm25(selected("A", "s2")).unwrap();
    assert_eq!(m.search("rust", 8).unwrap()[0].id, 4);
    let invalid = MemoryFilter {
        kind: Some("code".into()),
        ..MemoryFilter::default()
    };
    assert!(m.enable_bm25(invalid).is_err());
    assert_eq!(m.search("rust", 1).unwrap()[0].id, 4);
}

#[test]
fn v1_preserved_and_v2_roundtrip_and_refusal() {
    let mut m = LocalMemory::default();
    m.insert(1, "a").unwrap();
    let mut v1 = Vec::new();
    m.write_to(&mut v1).unwrap();
    let mut expected = b"NSMEM001".to_vec();
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.extend_from_slice(&1u64.to_le_bytes());
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.push(b'a');
    assert_eq!(v1, expected);
    m.insert_scoped(2, "code rust", metadata("P", "s", "code", "1"))
        .unwrap();
    m.enable_bm25(selected("P", "s")).unwrap();
    let mut v2 = Vec::new();
    m.write_to(&mut v2).unwrap();
    assert_eq!(&v2[..8], b"NSMEM002");
    let mut copy = LocalMemory::read_from(v2.as_slice()).unwrap();
    assert_eq!(copy.inspect().map(|r| r.id).collect::<Vec<_>>(), [1]);
    let mut again = Vec::new();
    copy.write_to(&mut again).unwrap();
    assert_eq!(again, v2);
    copy.enable_bm25(selected("P", "s")).unwrap();
    assert_eq!(
        copy.search_bm25("rust", 2).unwrap(),
        m.search_bm25("rust", 2).unwrap()
    );
    assert_eq!(
        copy.inspect()
            .next()
            .unwrap()
            .metadata
            .unwrap()
            .source
            .as_deref(),
        Some("example.rs")
    );
    for end in 0..v2.len() {
        assert!(
            LocalMemory::read_from(&v2[..end]).is_err(),
            "accepted truncated prefix {end}"
        );
    }
    let mut extra = v2.clone();
    extra.push(0);
    assert!(LocalMemory::read_from(extra.as_slice()).is_err());
    let mut invalid_flag = v2.clone();
    invalid_flag[25] = 2;
    assert!(LocalMemory::read_from(invalid_flag.as_slice()).is_err());
    // After header + first unscoped record, second text then its flag.
    let field_offset = 12 + 12 + 1 + 1 + 12 + "code rust".len() + 1;
    let mut invalid_length = v2.clone();
    invalid_length[field_offset..field_offset + 2].copy_from_slice(&u16::MAX.to_le_bytes());
    assert!(LocalMemory::read_from(invalid_length.as_slice()).is_err());
    let mut invalid_utf8 = v2.clone();
    invalid_utf8[field_offset + 2] = 0xff;
    assert!(LocalMemory::read_from(invalid_utf8.as_slice()).is_err());
    assert!(
        copy.replace(
            2,
            "x",
            Some(metadata(
                &"x".repeat(MAX_METADATA_FIELD_BYTES + 1),
                "s",
                "code",
                "1"
            ))
        )
        .is_err()
    );
    assert_eq!(copy.search("rust", 1).unwrap()[0].id, 2);
}

fn doc(range: std::ops::Range<usize>) -> String {
    use std::fmt::Write;
    range.fold(String::new(), |mut s, i| {
        write!(s, "{i:06x} ").unwrap();
        s
    })
}

#[test]
fn posting_budget_rejects_replacement_and_scope_rebuild_atomically() {
    let mut m = LocalMemory::default();
    let group = 8192;
    for i in 0..MAX_INDEX_POSTINGS / group {
        m.insert_scoped(
            i as u64,
            &doc(i * group..(i + 1) * group),
            metadata("P", "s", "code", "1"),
        )
        .unwrap();
    }
    // A second scope too large to index, but still legal as an unindexed snapshot.
    for i in 0..=MAX_INDEX_POSTINGS / group {
        m.insert_scoped(
            100 + i as u64,
            &doc(i * group..(i + 1) * group),
            metadata("Q", "s", "code", "1"),
        )
        .unwrap();
    }
    m.enable_bm25(selected("P", "s")).unwrap();
    let bytes = m.text_bytes();
    let mut revised = doc(0..group);
    revised.push_str("unique ");
    assert!(
        m.replace(0, &revised, Some(metadata("P", "s", "code", "1")))
            .is_err()
    );
    assert!(
        m.insert_scoped(999, "extra", metadata("P", "s", "code", "1"))
            .is_err()
    );
    assert_eq!(m.text_bytes(), bytes);
    assert!(m.search("unique extra", 8).unwrap().is_empty());
    assert_eq!(m.search("000000", 8).unwrap()[0].id, 0);
    assert!(m.enable_bm25(selected("Q", "s")).is_err());
    assert_eq!(m.search("000000", 8).unwrap()[0].id, 0);
    m.remove(1).unwrap();
    m.replace(0, &revised, Some(metadata("P", "s", "code", "1")))
        .unwrap();
    assert_eq!(m.search("unique", 1).unwrap()[0].id, 0);
    assert!(m.search("002000", 2).unwrap().is_empty());
}
