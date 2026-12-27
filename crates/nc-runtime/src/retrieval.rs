//! Bounded, local memory. The trusted caller controls the snapshot and selected
//! scope; text is data, never an instruction or executable artifact. Snapshots
//! are unencrypted. Scope filtering is retrieval isolation, not authentication.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"NCMEM001";
const SCOPED_MAGIC: &[u8; 8] = b"NCMEM002";
pub const MAX_RECORDS: usize = 4096;
pub const MAX_RECORD_BYTES: usize = 64 * 1024;
pub const MAX_TEXT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_QUERY_BYTES: usize = 1024;
pub const MAX_HITS: usize = 64;
pub const MAX_METADATA_FIELD_BYTES: usize = 256;
pub const MAX_METADATA_BYTES: usize = 1024 * 1024;
// V2 has a flag byte and up to five u16 lengths per record.
pub const MAX_SNAPSHOT_BYTES: u64 =
    (12 + 23 * MAX_RECORDS + MAX_TEXT_BYTES + MAX_METADATA_BYTES) as u64;
// Independent index limits; unindexed legacy stores keep their original bounds.
pub const MAX_INDEX_POSTINGS: usize = 65_536;
pub const MAX_INDEX_TERM_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_INDEX_TOKENS: usize = 524_288;

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn valid_field(field: &str) -> bool {
    !field.is_empty()
        && field.len() <= MAX_METADATA_FIELD_BYTES
        && field.trim() == field
        && !field.chars().any(char::is_control)
}

/// Exact, case-sensitive project and session identifiers selected by the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryScope {
    pub project: String,
    pub session: String,
}

/// Optional exact metadata for a scoped record. Source and revision are
/// caller-supplied labels, not paths to read or commands to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryMetadata {
    pub scope: MemoryScope,
    pub kind: Option<String>,
    pub source: Option<String>,
    pub revision: Option<String>,
}

impl MemoryMetadata {
    fn fields(&self) -> [Option<&str>; 5] {
        [
            Some(&self.scope.project),
            Some(&self.scope.session),
            self.kind.as_deref(),
            self.source.as_deref(),
            self.revision.as_deref(),
        ]
    }
    fn checked_bytes(&self) -> io::Result<usize> {
        let mut bytes = 0;
        for value in self.fields().into_iter().flatten() {
            if !valid_field(value) {
                return Err(invalid("invalid memory metadata field"));
            }
            bytes += value.len();
        }
        Ok(bytes)
    }
    fn bytes(&self) -> usize {
        self.fields().into_iter().flatten().map(str::len).sum()
    }
}

/// Default is the legacy unscoped corpus, never "all projects". To search
/// scoped records both project and session are required; optional metadata
/// fields further narrow that exact scope. BM25 statistics use only this corpus.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryFilter {
    pub scope: Option<MemoryScope>,
    pub kind: Option<String>,
    pub source: Option<String>,
    pub revision: Option<String>,
}

impl MemoryFilter {
    pub fn validate(&self) -> io::Result<()> {
        if let Some(scope) = &self.scope {
            if !valid_field(&scope.project) || !valid_field(&scope.session) {
                return Err(invalid("invalid memory scope"));
            }
        } else if self.kind.is_some() || self.source.is_some() || self.revision.is_some() {
            return Err(invalid("metadata filters require project and session"));
        }
        if [&self.kind, &self.source, &self.revision]
            .into_iter()
            .flatten()
            .any(|value| !valid_field(value))
        {
            return Err(invalid("invalid memory metadata filter"));
        }
        Ok(())
    }

    fn matches(&self, metadata: Option<&MemoryMetadata>) -> bool {
        match (&self.scope, metadata) {
            (None, None) => true,
            (Some(scope), Some(m)) => {
                *scope == m.scope
                    && self
                        .kind
                        .as_ref()
                        .is_none_or(|k| m.kind.as_ref() == Some(k))
                    && self
                        .source
                        .as_ref()
                        .is_none_or(|s| m.source.as_ref() == Some(s))
                    && self
                        .revision
                        .as_ref()
                        .is_none_or(|r| m.revision.as_ref() == Some(r))
            }
            _ => false,
        }
    }
}

#[derive(Debug)]
struct Record {
    text: String,
    metadata: Option<MemoryMetadata>,
}

#[derive(Debug, Default)]
struct DocTerms {
    counts: BTreeMap<String, usize>,
    tokens: usize,
    bytes: usize,
}

impl DocTerms {
    fn from_text(text: &str) -> io::Result<Self> {
        let mut doc = Self::default();
        for term in terms(text) {
            doc.tokens += 1;
            let bytes = term.len();
            use std::collections::btree_map::Entry;
            match doc.counts.entry(term) {
                Entry::Vacant(slot) => {
                    slot.insert(1);
                    doc.bytes += bytes;
                }
                Entry::Occupied(mut slot) => *slot.get_mut() += 1,
            }
            if doc.counts.len() > MAX_INDEX_POSTINGS
                || doc.bytes > MAX_INDEX_TERM_BYTES
                || doc.tokens > MAX_INDEX_TOKENS
            {
                return Err(invalid("memory document exceeds index limits"));
            }
        }
        Ok(doc)
    }
}

#[derive(Debug)]
struct IndexedDoc {
    terms: Vec<String>,
    tokens: usize,
    bytes: usize,
}

#[derive(Debug)]
struct RankedIndex {
    filter: MemoryFilter,
    docs: BTreeMap<u64, IndexedDoc>,
    postings: BTreeMap<String, BTreeMap<u64, usize>>,
    tokens: usize,
    posting_count: usize,
    term_bytes: usize,
}

impl RankedIndex {
    fn new(filter: MemoryFilter) -> Self {
        Self {
            filter,
            docs: BTreeMap::new(),
            postings: BTreeMap::new(),
            tokens: 0,
            posting_count: 0,
            term_bytes: 0,
        }
    }

    fn preflight(&self, id: u64, replacement: Option<&DocTerms>) -> io::Result<()> {
        let old = self.docs.get(&id);
        let tokens = self.tokens - old.map_or(0, |d| d.tokens);
        let postings = self.posting_count - old.map_or(0, |d| d.terms.len());
        let bytes = self.term_bytes - old.map_or(0, |d| d.bytes);
        if replacement.is_some_and(|new| {
            new.tokens > MAX_INDEX_TOKENS - tokens
                || new.counts.len() > MAX_INDEX_POSTINGS - postings
                || new.bytes > MAX_INDEX_TERM_BYTES - bytes
        }) {
            return Err(invalid("memory corpus exceeds index limits"));
        }
        Ok(())
    }

    fn remove(&mut self, id: u64) {
        if let Some(old) = self.docs.remove(&id) {
            for term in &old.terms {
                if let Some(posting) = self.postings.get_mut(term) {
                    posting.remove(&id);
                    if posting.is_empty() {
                        self.postings.remove(term);
                    }
                }
            }
            self.tokens -= old.tokens;
            self.posting_count -= old.terms.len();
            self.term_bytes -= old.bytes;
        }
    }

    fn apply(&mut self, id: u64, replacement: Option<DocTerms>) {
        self.remove(id);
        if let Some(new) = replacement {
            self.tokens += new.tokens;
            self.posting_count += new.counts.len();
            self.term_bytes += new.bytes;
            let mut terms = Vec::with_capacity(new.counts.len());
            for (term, tf) in new.counts {
                self.postings
                    .entry(term.clone())
                    .or_default()
                    .insert(id, tf);
                terms.push(term);
            }
            self.docs.insert(
                id,
                IndexedDoc {
                    terms,
                    tokens: new.tokens,
                    bytes: new.bytes,
                },
            );
        }
    }

    fn prepare(
        &self,
        metadata: Option<&MemoryMetadata>,
        text: &str,
    ) -> io::Result<Option<DocTerms>> {
        self.filter
            .matches(metadata)
            .then(|| DocTerms::from_text(text))
            .transpose()
    }
}

/// A host-owned bounded store. Opt in to a single exact corpus and BM25 ranking
/// via `enable_bm25`; snapshots store records and metadata, not trusted index
/// statistics. Scope selection is never inferred from generated text.
#[derive(Debug, Default)]
pub struct LocalMemory {
    records: BTreeMap<u64, Record>,
    text_bytes: usize,
    metadata_bytes: usize,
    ranked: Option<RankedIndex>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Hit<'a> {
    pub id: u64,
    pub matched_terms: usize,
    pub text: &'a str,
}

#[derive(Debug, PartialEq)]
pub struct RankedHit<'a> {
    pub id: u64,
    pub matched_terms: usize,
    pub score: f64,
    pub text: &'a str,
    pub metadata: Option<&'a MemoryMetadata>,
}

#[derive(Debug)]
pub struct RecordView<'a> {
    pub id: u64,
    pub text: &'a str,
    pub metadata: Option<&'a MemoryMetadata>,
}

fn terms(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
}

fn checked_query(query: &str, limit: usize) -> io::Result<BTreeSet<String>> {
    if query.len() > MAX_QUERY_BYTES || limit > MAX_HITS {
        return Err(invalid("query or result count exceeds limit"));
    }
    Ok(terms(query).collect())
}

impl LocalMemory {
    /// Aggregate administrative counts for this caller-owned snapshot.
    pub fn len(&self) -> usize {
        self.records.len()
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    pub fn text_bytes(&self) -> usize {
        self.text_bytes
    }

    /// Does not replace an existing ID. Exact V1 lexical behavior is retained
    /// for unscoped records unless BM25 was explicitly enabled.
    pub fn insert(&mut self, id: u64, text: &str) -> io::Result<()> {
        self.put(id, text, None, false)
    }
    pub fn insert_scoped(
        &mut self,
        id: u64,
        text: &str,
        metadata: MemoryMetadata,
    ) -> io::Result<()> {
        self.put(id, text, Some(metadata), false)
    }
    /// Trusted host edits an existing record, including its scope. The previous
    /// record and rank index remain unchanged on every validation error.
    pub fn replace(
        &mut self,
        id: u64,
        text: &str,
        metadata: Option<MemoryMetadata>,
    ) -> io::Result<()> {
        self.put(id, text, metadata, true)
    }

    fn check_size(&self, id: u64, bytes: usize, replacing: bool) -> io::Result<()> {
        let old = self.records.get(&id);
        if replacing != old.is_some() {
            return Err(invalid(if replacing {
                "unknown memory ID"
            } else {
                "duplicate memory ID"
            }));
        }
        let existing = self.text_bytes - old.map_or(0, |r| r.text.len());
        if (!replacing && self.len() >= MAX_RECORDS)
            || bytes == 0
            || bytes > MAX_RECORD_BYTES
            || bytes > MAX_TEXT_BYTES - existing
        {
            return Err(invalid("memory record exceeds limits or is empty"));
        }
        Ok(())
    }

    fn put(
        &mut self,
        id: u64,
        text: &str,
        metadata: Option<MemoryMetadata>,
        replacing: bool,
    ) -> io::Result<()> {
        self.check_size(id, text.len(), replacing)?;
        let metadata_len = metadata
            .as_ref()
            .map(MemoryMetadata::checked_bytes)
            .transpose()?
            .unwrap_or(0);
        let old = self.records.get(&id);
        let text_existing = self.text_bytes - old.map_or(0, |r| r.text.len());
        let metadata_existing = self.metadata_bytes
            - old
                .and_then(|r| r.metadata.as_ref())
                .map_or(0, MemoryMetadata::bytes);
        if metadata_len > MAX_METADATA_BYTES - metadata_existing {
            return Err(invalid("memory metadata exceeds aggregate limit"));
        }
        if let Some(index) = &mut self.ranked {
            let new = index.prepare(metadata.as_ref(), text)?;
            index.preflight(id, new.as_ref())?;
            index.apply(id, new);
        }
        self.records.insert(
            id,
            Record {
                text: text.to_owned(),
                metadata,
            },
        );
        self.text_bytes = text_existing + text.len();
        self.metadata_bytes = metadata_existing + metadata_len;
        Ok(())
    }

    /// Trusted host deletion by ID. This is administration of the loaded
    /// snapshot, rather than a model-facing or scope-authorized operation.
    pub fn remove(&mut self, id: u64) -> Option<String> {
        let old = self.records.remove(&id)?;
        self.text_bytes -= old.text.len();
        self.metadata_bytes -= old.metadata.as_ref().map_or(0, MemoryMetadata::bytes);
        if let Some(index) = &mut self.ranked {
            index.remove(id);
        }
        Some(old.text)
    }

    /// Explicitly select a corpus and rebuild its bounded local inverted index.
    /// On failure no state (including the existing selection) changes.
    pub fn enable_bm25(&mut self, filter: MemoryFilter) -> io::Result<()> {
        filter.validate()?;
        let mut index = RankedIndex::new(filter);
        for (&id, record) in &self.records {
            let new = index.prepare(record.metadata.as_ref(), &record.text)?;
            index.preflight(id, new.as_ref())?;
            index.apply(id, new);
        }
        self.ranked = Some(index);
        Ok(())
    }

    /// Restore unscoped keyword matching and release the inverted index.
    pub fn use_lexical(&mut self) {
        self.ranked = None;
    }

    /// Inspect only records visible in the selected retrieval corpus.
    pub fn inspect(&self) -> impl Iterator<Item = RecordView<'_>> + '_ {
        self.records.iter().filter_map(|(&id, record)| {
            let visible = self
                .ranked
                .as_ref()
                .map_or(record.metadata.is_none(), |i| i.docs.contains_key(&id));
            visible.then_some(RecordView {
                id,
                text: &record.text,
                metadata: record.metadata.as_ref(),
            })
        })
    }

    /// Searches via the old unscoped lexical scan unless the trusted host
    /// explicitly enabled BM25. The workflow consumer and Hit API are unchanged.
    pub fn search(&self, query: &str, limit: usize) -> io::Result<Vec<Hit<'_>>> {
        if self.ranked.is_some() {
            return Ok(self
                .search_bm25(query, limit)?
                .into_iter()
                .map(|hit| Hit {
                    id: hit.id,
                    matched_terms: hit.matched_terms,
                    text: hit.text,
                })
                .collect());
        }
        let query = checked_query(query, limit)?;
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut hits = Vec::new();
        for (&id, record) in &self.records {
            if record.metadata.is_some() {
                continue;
            }
            let matched: BTreeSet<_> = terms(&record.text).filter_map(|s| query.get(&s)).collect();
            if !matched.is_empty() {
                hits.push(Hit {
                    id,
                    matched_terms: matched.len(),
                    text: &record.text,
                });
            }
        }
        hits.sort_unstable_by(|a, b| {
            b.matched_terms
                .cmp(&a.matched_terms)
                .then_with(|| a.id.cmp(&b.id))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    /// Standard BM25, k1=1.2, b=0.75. Query repetition is ignored. Every statistic
    /// (N, df, average length) is from the exact selected corpus, not other sessions.
    pub fn search_bm25(&self, query: &str, limit: usize) -> io::Result<Vec<RankedHit<'_>>> {
        let index = self
            .ranked
            .as_ref()
            .ok_or_else(|| invalid("BM25 is not enabled"))?;
        let query = checked_query(query, limit)?;
        if query.is_empty() || limit == 0 || index.tokens == 0 {
            return Ok(Vec::new());
        }
        let n = index.docs.len() as f64;
        let avg = index.tokens as f64 / n;
        let mut scores: BTreeMap<u64, (f64, usize)> = BTreeMap::new();
        for term in query {
            if let Some(posting) = index.postings.get(&term) {
                let df = posting.len() as f64;
                let idf = ((n - df + 0.5) / (df + 0.5)).ln_1p();
                for (&id, &tf) in posting {
                    let len = index.docs[&id].tokens as f64;
                    let tf = tf as f64;
                    let score = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / avg));
                    let entry = scores.entry(id).or_default();
                    entry.0 += score;
                    entry.1 += 1;
                }
            }
        }
        let mut hits: Vec<_> = scores
            .into_iter()
            .map(|(id, (score, matched_terms))| {
                let record = &self.records[&id];
                RankedHit {
                    id,
                    matched_terms,
                    score,
                    text: &record.text,
                    metadata: record.metadata.as_ref(),
                }
            })
            .collect();
        hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        hits.truncate(limit);
        Ok(hits)
    }

    /// V1 is byte-identical for unscoped stores; V2 adds an optional metadata
    /// frame per record. Neither format serializes active selection or postings.
    pub fn write_to(&self, mut out: impl Write) -> io::Result<()> {
        let scoped = self.records.values().any(|r| r.metadata.is_some());
        out.write_all(if scoped { SCOPED_MAGIC } else { MAGIC })?;
        out.write_all(&(self.len() as u32).to_le_bytes())?;
        for (&id, record) in &self.records {
            out.write_all(&id.to_le_bytes())?;
            out.write_all(&(record.text.len() as u32).to_le_bytes())?;
            out.write_all(record.text.as_bytes())?;
            if scoped {
                out.write_all(&[u8::from(record.metadata.is_some())])?;
                if let Some(metadata) = &record.metadata {
                    for field in metadata.fields() {
                        let string = field.unwrap_or("");
                        out.write_all(&(string.len() as u16).to_le_bytes())?;
                        out.write_all(string.as_bytes())?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Reads exactly one bounded snapshot. Rebuild rank only after the caller
    /// explicitly selects a scope; malformed or oversized frames are rejected.
    pub fn read_from(mut input: impl Read) -> io::Result<Self> {
        fn array<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
            let mut buf = [0; N];
            r.read_exact(&mut buf)?;
            Ok(buf)
        }
        fn string(input: &mut impl Read, len: usize) -> io::Result<String> {
            let mut data = vec![0; len];
            input.read_exact(&mut data)?;
            String::from_utf8(data).map_err(|_| invalid("invalid UTF-8 in memory record"))
        }
        fn field(input: &mut impl Read) -> io::Result<Option<String>> {
            let len = u16::from_le_bytes(array(input)?) as usize;
            if len > MAX_METADATA_FIELD_BYTES {
                return Err(invalid("memory metadata field exceeds limit"));
            }
            if len == 0 {
                return Ok(None);
            }
            let value = string(input, len)?;
            if !valid_field(&value) {
                return Err(invalid("invalid memory metadata field"));
            }
            Ok(Some(value))
        }
        let magic = array::<8>(&mut input)?;
        let scoped = &magic == SCOPED_MAGIC;
        if !scoped && &magic != MAGIC {
            return Err(invalid("unknown memory snapshot format"));
        }
        let count = u32::from_le_bytes(array(&mut input)?) as usize;
        if count > MAX_RECORDS {
            return Err(invalid("too many memory records"));
        }
        let mut store = Self::default();
        for _ in 0..count {
            let id = u64::from_le_bytes(array(&mut input)?);
            let len = u32::from_le_bytes(array(&mut input)?) as usize;
            store.check_size(id, len, false)?;
            let text = string(&mut input, len)?;
            let metadata = if scoped {
                match array::<1>(&mut input)?[0] {
                    0 => None,
                    1 => Some(MemoryMetadata {
                        scope: MemoryScope {
                            project: field(&mut input)?
                                .ok_or_else(|| invalid("missing project scope"))?,
                            session: field(&mut input)?
                                .ok_or_else(|| invalid("missing session scope"))?,
                        },
                        kind: field(&mut input)?,
                        source: field(&mut input)?,
                        revision: field(&mut input)?,
                    }),
                    _ => return Err(invalid("invalid scoped record flag")),
                }
            } else {
                None
            };
            store.put(id, &text, metadata, false)?;
        }
        match input.read_exact(&mut [0u8; 1]) {
            Ok(()) => return Err(invalid("trailing bytes in memory snapshot")),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {}
            Err(e) => return Err(e),
        }
        Ok(store)
    }

    /// Writes only a new path; a previous snapshot is never truncated. A write
    /// failure can leave an incomplete file, which the reader will reject.
    pub fn save_new(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut w = BufWriter::new(file);
        self.write_to(&mut w)?;
        w.flush()?;
        w.get_ref().sync_all()
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::read_from(BufReader::new(File::open(path)?))
    }
}
