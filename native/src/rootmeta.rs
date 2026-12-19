//! Reads a TTree's branch metadata straight from a ROOT file: the top directory's keys, the
//! TTree object, and per branch where its baskets are and how its values are laid out.
//!
//! This replaces opening the file with uproot, which deserializes every TBranch, TLeaf and
//! streamer in Python (about 17 ms per JetClass file) before a single basket is read. The parser
//! only accepts the layout modern ROOT 6 writes, with the class versions uproot reads it as:
//! TTree v20, TBranch v13, TBranchElement v10, TLeaf v2 and its numeric subclasses. A tree with
//! anything else (other versions, sub-branches, embedded baskets, subdirectories, TBranchObject...)
//! is an error, and the caller opens that file with uproot as before.
//!
//! Per branch it reports the same decision uproot's interpretation makes for the cases the basket
//! decoder handles, or no spec when uproot would interpret the branch differently:
//! - `TBranch` with one numeric leaf, no fixed dimensions: flat, or jagged with no header if the
//!   leaf has a counter (`x[n]`)
//! - top-level `TBranchElement` of `vector<T>` for a numeric `T`: jagged with a 10-byte header

use std::collections::HashMap;
use std::fs::File;

use crate::root::{decompress, read_at, Result};

const BYTE_COUNT_MASK: u32 = 0x4000_0000;
const CLASS_MASK: u32 = 0x8000_0000;
const NEW_CLASS_TAG: u32 = 0xFFFF_FFFF;
const MAP_OFFSET: usize = 2;
const IS_REFERENCED: u32 = 1 << 4;
const MEMBERWISE: i64 = 0x4000;
/// TObject: a version this large is really the top of a byte count
const BYTE_COUNT_VMASK: i64 = 0x4000;

/// Where a branch's baskets are and the numpy dtype (native byte order) of its values.
pub struct MetaSpec {
    pub seeks: Vec<i64>,
    pub nbytes: Vec<i64>,
    pub entries: Vec<i64>,
    pub dtype: &'static str,
    pub itemsize: usize,
    pub jagged: bool,
    pub header_bytes: usize,
}

pub struct BranchMeta {
    pub name: String,
    /// None when uproot would interpret the branch in a way the decoder doesn't handle
    pub spec: Option<MetaSpec>,
}

pub struct TreeMeta {
    pub name: String,
    pub entries: i64,
    pub branches: Vec<BranchMeta>,
}

/// A cursor over one object's uncompressed bytes. `origin` is the key length: ROOT's object
/// references count from the start of the key, not of the object.
struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
    origin: usize,
    classes: HashMap<usize, String>,
}

/// Where a streamed object ends, from its byte count.
struct Header {
    version: i64,
    end: Option<usize>,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.b.len() - self.pos {
            return Err("TTree metadata ends early".into());
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i16(&mut self) -> Result<i64> {
        let s = self.take(2)?;
        Ok(i16::from_be_bytes([s[0], s[1]]) as i64)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn i32(&mut self) -> Result<i64> {
        Ok(self.u32()? as i32 as i64)
    }
    fn i64(&mut self) -> Result<i64> {
        let s = self.take(8)?;
        Ok(i64::from_be_bytes(s.try_into().unwrap()))
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(|_| ())
    }
    fn string(&mut self) -> Result<String> {
        let mut n = self.u8()? as usize;
        if n == 255 {
            n = self.u32()? as usize;
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn cstring(&mut self) -> Result<String> {
        let rest = &self.b[self.pos..];
        let n = rest
            .iter()
            .position(|&c| c == 0)
            .ok_or("unterminated class name")?;
        let s = String::from_utf8_lossy(&rest[..n]).into_owned();
        self.pos += n + 1;
        Ok(s)
    }

    /// Byte count (if present) and class version, as uproot's `numbytes_version`.
    fn header(&mut self) -> Result<Header> {
        let start = self.pos;
        let n = self.u32()?;
        if n & BYTE_COUNT_MASK != 0 {
            let end = start + 4 + (n & !BYTE_COUNT_MASK) as usize;
            if end > self.b.len() {
                return Err("byte count overruns the TTree".into());
            }
            let version = self.i16()?;
            if version & MEMBERWISE != 0 {
                return Err("memberwise streaming".into());
            }
            Ok(Header {
                version,
                end: Some(end),
            })
        } else {
            self.pos = start;
            Ok(Header {
                version: self.i16()?,
                end: None,
            })
        }
    }

    fn end(&mut self, h: &Header) -> Result<()> {
        match h.end {
            Some(end) if end >= self.pos => {
                self.pos = end;
                Ok(())
            }
            Some(_) => Err("object overruns its byte count".into()),
            None => Err("object without a byte count".into()),
        }
    }

    /// A whole object whose contents don't matter (TAttLine, TIOFeatures...).
    fn skip_object(&mut self) -> Result<()> {
        let h = self.header()?;
        self.end(&h)
    }

    fn tobject(&mut self) -> Result<()> {
        if self.i16()? & BYTE_COUNT_VMASK != 0 {
            self.skip(4)?;
        }
        self.skip(4)?; // fUniqueID
        if self.u32()? & IS_REFERENCED != 0 {
            self.skip(2)?;
        }
        Ok(())
    }

    /// TNamed: (name, title).
    fn tnamed(&mut self) -> Result<(String, String)> {
        let h = self.header()?;
        self.tobject()?;
        let name = self.string()?;
        let title = self.string()?;
        self.end(&h)?;
        Ok((name, title))
    }

    /// The start of `ReadObjectAny`: None for a null pointer or a reference to an object
    /// already read; else the object's class name and where it ends.
    fn object_any(&mut self) -> Result<Option<(String, usize)>> {
        let beg = self.pos;
        let bcnt = self.u32()?;
        if bcnt & BYTE_COUNT_MASK == 0 || bcnt == NEW_CLASS_TAG {
            // no byte count: a null pointer, or a reference to an object read before
            return match bcnt {
                0 => Ok(None),
                NEW_CLASS_TAG => Err("object without a byte count".into()),
                t if t & CLASS_MASK == 0 => Ok(Some((String::new(), self.pos))),
                _ => Err("class reference without a byte count".into()),
            };
        }
        let end = beg + 4 + (bcnt & !BYTE_COUNT_MASK) as usize;
        if end > self.b.len() {
            return Err("byte count overruns the TTree".into());
        }
        let tag_at = self.pos;
        let tag = self.u32()?;
        let class = if tag == NEW_CLASS_TAG {
            let name = self.cstring()?;
            self.classes
                .insert(tag_at + self.origin + MAP_OFFSET, name.clone());
            name
        } else if tag & CLASS_MASK != 0 {
            let at = (tag & !CLASS_MASK) as usize;
            self.classes
                .get(&at)
                .cloned()
                .ok_or("unknown class reference")?
        } else {
            return Err("object reference with a byte count".into());
        };
        Ok(Some((class, end)))
    }

    /// TObjArray header: (number of slots).
    fn tobjarray(&mut self) -> Result<usize> {
        self.header()?;
        self.tobject()?;
        self.string()?;
        let n = self.i32()?;
        self.skip(4)?; // fLowerBound
        usize::try_from(n).map_err(|_| "negative TObjArray size".into())
    }

    fn i64_array(&mut self, n: usize) -> Result<Vec<i64>> {
        (0..n).map(|_| self.i64()).collect()
    }
}

struct Leaf {
    class: String,
    title: String,
    len: i64,
    unsigned: bool,
    counted: bool,
    ftype: i64,
}

fn leaf(c: &mut Cursor, class: String, end: usize) -> Result<Leaf> {
    let outer = c.header()?;
    if outer.version != 1 {
        return Err(format!("{class} version {}", outer.version));
    }
    let base = c.header()?;
    if base.version != 2 {
        return Err(format!("TLeaf version {}", base.version));
    }
    let (_, title) = c.tnamed()?;
    let len = c.i32()?;
    c.skip(8)?; // fLenType, fOffset
    c.skip(1)?; // fIsRange
    let unsigned = c.u8()? != 0;
    let counted = match c.object_any()? {
        None => false,
        Some((_, obj_end)) => {
            c.pos = obj_end;
            true
        }
    };
    c.end(&base)?;
    let ftype = if class == "TLeafElement" {
        c.skip(4)?; // fID
        c.i32()?
    } else {
        0
    };
    c.pos = end;
    Ok(Leaf {
        class,
        title,
        len,
        unsigned,
        counted,
        ftype,
    })
}

/// numpy dtype (native order) and itemsize of a numeric leaf, as uproot's `_leaf_to_dtype`.
fn leaf_dtype(l: &Leaf) -> Option<(&'static str, usize)> {
    Some(match (l.class.as_str(), l.unsigned) {
        ("TLeafO", _) => ("bool", 1),
        ("TLeafB", false) => ("int8", 1),
        ("TLeafB", true) => ("uint8", 1),
        ("TLeafS", false) => ("int16", 2),
        ("TLeafS", true) => ("uint16", 2),
        ("TLeafI", false) => ("int32", 4),
        ("TLeafI", true) => ("uint32", 4),
        ("TLeafL" | "TLeafG", false) => ("int64", 8),
        ("TLeafL" | "TLeafG", true) => ("uint64", 8),
        ("TLeafF", _) => ("float32", 4),
        ("TLeafD", _) => ("float64", 8),
        _ => return None,
    })
}

/// `T` of `vector<T>` as uproot's `parse_typename` reads it, for the numeric `T`s it turns into
/// `AsJagged(AsDtype, header_bytes=10)`.
fn vector_dtype(class_name: &str) -> Option<(&'static str, usize)> {
    let squeeze = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let inner = class_name
        .trim()
        .strip_prefix("vector<")?
        .strip_suffix('>')?;
    let t = match inner.split_once(',') {
        None => squeeze(inner),
        Some((t, alloc)) => {
            let t = squeeze(t);
            let alloc: String = alloc.split_whitespace().collect();
            if alloc
                != format!(
                    "ROOT::Detail::VecOps::RAdoptAllocator<{}>",
                    t.replace(' ', "")
                )
            {
                return None;
            }
            t
        }
    };
    Some(match t.as_str() {
        "bool" | "Bool_t" => ("bool", 1),
        "char" | "signed char" | "Char_t" => ("int8", 1),
        "unsigned char" | "UChar_t" => ("uint8", 1),
        "short" | "Short_t" => ("int16", 2),
        "unsigned short" | "UShort_t" => ("uint16", 2),
        "int" | "Int_t" => ("int32", 4),
        "unsigned int" | "UInt_t" => ("uint32", 4),
        "long" | "long long" | "Long_t" | "Long64_t" => ("int64", 8),
        "unsigned long" | "unsigned long long" | "ULong_t" | "ULong64_t" => ("uint64", 8),
        "float" | "Float_t" => ("float32", 4),
        "double" | "Double_t" => ("float64", 8),
        _ => return None,
    })
}

/// A leaf title with a fixed dimension, like `x[3]` or `x[n][2]`: uproot gives those a subarray
/// dtype, which the decoder doesn't handle.
fn has_fixed_dims(title: &str) -> bool {
    title.split('[').skip(1).any(|part| {
        part.split(']')
            .next()
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()))
    })
}

/// One top-level branch: TBranch v13 or TBranchElement v10.
fn branch(c: &mut Cursor, class: &str, end: usize) -> Result<BranchMeta> {
    let element = match class {
        "TBranch" => false,
        "TBranchElement" => true,
        other => return Err(format!("{other} branch")),
    };
    let outer = if element {
        let h = c.header()?;
        if h.version != 10 {
            return Err(format!("TBranchElement version {}", h.version));
        }
        Some(h)
    } else {
        None
    };
    let base = c.header()?;
    if base.version != 13 {
        return Err(format!("TBranch version {}", base.version));
    }
    let (name, _) = c.tnamed()?;
    c.skip_object()?; // TAttFill
    c.skip(12)?; // fCompress, fBasketSize, fEntryOffsetLen
    let write_basket = c.i32()?;
    c.skip(8)?; // fEntryNumber
    c.skip_object()?; // fIOFeatures
    c.skip(4)?; // fOffset
    let max_baskets = c.u32()? as usize;
    c.skip(4)?; // fSplitLevel
    let entries = c.i64()?;
    c.skip(32)?; // fFirstEntry, fTotBytes, fZipBytes

    let n = c.tobjarray()?;
    for _ in 0..n {
        if c.object_any()?.is_some() {
            return Err(format!("branch {name} has sub-branches"));
        }
    }
    let n = c.tobjarray()?;
    let mut leaves = Vec::with_capacity(n);
    for _ in 0..n {
        match c.object_any()? {
            Some((class, end)) if !class.is_empty() => leaves.push(leaf(c, class, end)?),
            _ => return Err(format!("branch {name} has a shared leaf")),
        }
    }
    let n = c.tobjarray()?;
    for _ in 0..n {
        if c.object_any()?.is_some() {
            return Err(format!(
                "branch {name} has baskets embedded in the metadata"
            ));
        }
    }
    if max_baskets > (c.b.len() - c.pos) / 20 {
        return Err("fMaxBaskets overruns the TTree".into());
    }
    c.skip(1)?;
    let bytes: Vec<i64> = (0..max_baskets).map(|_| c.i32()).collect::<Result<_>>()?;
    c.skip(1)?;
    let basket_entry = c.i64_array(max_baskets)?;
    c.skip(1)?;
    let seek = c.i64_array(max_baskets)?;
    c.end(&base)?;

    let mut dtype = None;
    if element {
        let class_name = c.string()?;
        c.string()?; // fParentName
        c.string()?; // fClonesName
        c.skip(10)?; // fCheckSum, fClassVersion, fID
        c.skip(4)?; // fType
        let streamer_type = c.i32()?;
        // uproot reads the vector through fClassName only when the leaf isn't numeric
        if let [l] = leaves.as_slice() {
            if l.class == "TLeafElement" && l.ftype == -1 && streamer_type != 65 {
                dtype = vector_dtype(&class_name).map(|(d, s)| (d, s, true, 10));
            }
        }
        c.end(outer.as_ref().unwrap())?;
    } else if let [l] = leaves.as_slice() {
        if l.len == 1 && !has_fixed_dims(&l.title) {
            dtype = leaf_dtype(l).map(|(d, s)| (d, s, l.counted, 0));
        }
    }
    if c.pos != end {
        return Err(format!(
            "branch {name} doesn't end where its byte count says"
        ));
    }

    // uproot's normal (non-embedded) baskets: up to the first zero seek or fWriteBasket
    let normal = seek
        .iter()
        .enumerate()
        .take_while(|&(i, &s)| s != 0 && i as i64 != write_basket)
        .count();
    let spec = dtype.and_then(|(dtype, itemsize, jagged, header_bytes)| {
        // uproot reads the last basket's header when fBasketEntry has no closing entry: rare,
        // left to it; and it refuses a branch whose baskets don't add up to fEntries
        if normal >= basket_entry.len() && normal > 0 {
            return None;
        }
        let offsets = if normal == 0 {
            vec![0]
        } else {
            basket_entry[..=normal].to_vec()
        };
        if *offsets.last().unwrap() != entries {
            return None;
        }
        Some(MetaSpec {
            seeks: seek[..normal].to_vec(),
            nbytes: bytes[..normal].to_vec(),
            entries: offsets,
            dtype,
            itemsize,
            jagged,
            header_bytes,
        })
    });
    Ok(BranchMeta { name, spec })
}

fn tree(buf: &[u8], keylen: usize) -> Result<(i64, Vec<BranchMeta>)> {
    let mut c = Cursor {
        b: buf,
        pos: 0,
        origin: keylen,
        classes: HashMap::new(),
    };
    let h = c.header()?;
    if h.version != 20 {
        return Err(format!("TTree version {}", h.version));
    }
    c.tnamed()?;
    c.skip_object()?; // TAttLine
    c.skip_object()?; // TAttFill
    c.skip_object()?; // TAttMarker
    let entries = c.i64()?;
    c.skip(4 * 8 + 8 + 4 * 4)?;
    let n_cluster_range = c.u32()? as usize;
    c.skip(6 * 8)?;
    c.skip(1)?;
    c.skip(
        n_cluster_range
            .checked_mul(8)
            .ok_or("fNClusterRange overflows")?,
    )?;
    c.skip(1)?;
    c.skip(n_cluster_range * 8)?;
    c.skip_object()?; // fIOFeatures
    let n = c.tobjarray()?;
    let mut branches = Vec::with_capacity(n);
    for _ in 0..n {
        match c.object_any()? {
            Some((class, end)) if !class.is_empty() => branches.push(branch(&mut c, &class, end)?),
            _ => return Err("a TTree branch slot is not a branch".into()),
        }
    }
    Ok((entries, branches))
}

/// `n` bytes at `at`, which the file must hold: a corrupt size fails here, not in an allocation.
fn read_bytes(f: &File, at: i64, n: i64) -> Result<Vec<u8>> {
    let len = f
        .metadata()
        .map_err(|e| format!("reading the file: {e}"))?
        .len();
    let fits = u64::try_from(at)
        .ok()
        .zip(u64::try_from(n).ok())
        .is_some_and(|(at, n)| at.checked_add(n).is_some_and(|end| end <= len));
    if !fits {
        return Err("a seek or size in the file's keys is past its end".into());
    }
    let mut buf = vec![0u8; n as usize];
    read_at(f, &mut buf, at as u64).map_err(|e| format!("reading the file: {e}"))?;
    Ok(buf)
}

/// One TKey: (fNbytes, fObjlen, fKeylen, fCycle, fSeekKey, class name, name), plus its length.
struct Key {
    nbytes: i64,
    objlen: i64,
    keylen: i64,
    cycle: i64,
    seek: i64,
    class: String,
    name: String,
}

fn key(c: &mut Cursor) -> Result<Key> {
    let nbytes = c.i32()?;
    let version = c.i16()?;
    let objlen = c.i32()?;
    c.skip(4)?; // fDatime
    let keylen = c.i16()?;
    let cycle = c.i16()?;
    let seek = if version > 1000 { c.i64()? } else { c.i32()? };
    if version > 1000 {
        c.skip(8)?;
    } else {
        c.skip(4)?;
    } // fSeekPdir
    let class = c.string()?;
    let name = c.string()?;
    c.string()?; // fTitle
    Ok(Key {
        nbytes,
        objlen,
        keylen,
        cycle,
        seek,
        class,
        name,
    })
}

/// The object a key points at, decompressed: (bytes, key length).
fn object(f: &File, k: &Key) -> Result<(Vec<u8>, usize)> {
    let raw = read_bytes(f, k.seek, k.nbytes)?;
    let mut c = Cursor {
        b: &raw,
        pos: 0,
        origin: 0,
        classes: HashMap::new(),
    };
    let here = key(&mut c)?;
    let keylen = usize::try_from(here.keylen).map_err(|_| "negative key length")?;
    if keylen > raw.len() || !(0..1 << 30).contains(&here.objlen) {
        return Err("key overruns the object".into());
    }
    let data = &raw[keylen..];
    let objlen = here.objlen as usize;
    let out = if objlen == data.len() {
        data.to_vec()
    } else {
        decompress(data, objlen)?
    };
    Ok((out, keylen))
}

/// Branch metadata of the TTree `treename` (or of the file's only TTree) in a local ROOT file.
pub fn open_tree(path: &str, treename: Option<&str>) -> Result<TreeMeta> {
    let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let head = read_bytes(&f, 0, 64)?;
    if &head[..4] != b"root" {
        return Err("not a ROOT file".into());
    }
    let mut c = Cursor {
        b: &head,
        pos: 4,
        origin: 0,
        classes: HashMap::new(),
    };
    let version = c.i32()?;
    let begin = c.i32()?;
    let nbytes_name = if version < 1_000_000 {
        c.skip(16)?;
        c.i32()?
    } else {
        c.skip(24)?;
        c.i32()?
    };

    let dir = read_bytes(&f, begin + nbytes_name, 42)?;
    let mut c = Cursor {
        b: &dir,
        pos: 0,
        origin: 0,
        classes: HashMap::new(),
    };
    let dir_version = c.i16()?;
    c.skip(8)?; // fDatimeC, fDatimeM
    let nbytes_keys = c.i32()?;
    c.skip(4)?; // fNbytesName
    let seek_keys = if dir_version > 1000 {
        c.skip(16)?;
        c.i64()?
    } else {
        c.skip(8)?;
        c.i32()?
    };

    let list = read_bytes(&f, seek_keys, nbytes_keys)?;
    let mut c = Cursor {
        b: &list,
        pos: 0,
        origin: 0,
        classes: HashMap::new(),
    };
    let own = key(&mut c)?;
    c.pos = usize::try_from(own.keylen).map_err(|_| "negative key length")?;
    let nkeys = c.i32()?;
    let mut keys = Vec::new();
    for _ in 0..nkeys {
        keys.push(key(&mut c)?);
    }
    if keys.iter().any(|k| k.class.starts_with("TDirectory")) {
        return Err("the file has subdirectories".into()); // uproot searches them for trees
    }

    let name = match treename {
        Some(t) if t.contains(['/', ';']) => {
            return Err("tree path with a directory or cycle".into())
        }
        Some(t) => t.to_string(),
        None => {
            let mut names: Vec<&str> = keys
                .iter()
                .filter(|k| k.class == "TTree")
                .map(|k| k.name.as_str())
                .collect();
            names.sort_unstable();
            names.dedup();
            match names.as_slice() {
                [one] => one.to_string(),
                _ => return Err("not exactly one TTree in the file".into()),
            }
        }
    };
    let k = keys
        .iter()
        .filter(|k| k.name == name)
        .max_by_key(|k| k.cycle)
        .ok_or_else(|| format!("no {name} in the file"))?;
    if k.class != "TTree" {
        return Err(format!("{name} is a {}", k.class));
    }
    let (buf, keylen) = object(&f, k)?;
    let (entries, branches) = tree(&buf, keylen)?;
    Ok(TreeMeta {
        name,
        entries,
        branches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_types_follow_uproot() {
        assert_eq!(vector_dtype("vector<float>"), Some(("float32", 4)));
        assert_eq!(
            vector_dtype("vector<float,ROOT::Detail::VecOps::RAdoptAllocator<float> >"),
            Some(("float32", 4))
        );
        assert_eq!(
            vector_dtype("vector<unsigned  long long>"),
            Some(("uint64", 8))
        );
        assert_eq!(vector_dtype("vector<Long64_t>"), Some(("int64", 8)));
        assert_eq!(vector_dtype("vector<float,std::allocator<float> >"), None);
        assert_eq!(vector_dtype("vector<Double32_t>"), None);
        assert_eq!(vector_dtype("vector<int32_t>"), None);
        assert_eq!(vector_dtype("vector<vector<float> >"), None);
        assert_eq!(vector_dtype("set<int>"), None);
    }

    #[test]
    fn fixed_dimensions_in_leaf_titles() {
        assert!(!has_fixed_dims("x"));
        assert!(!has_fixed_dims("x[n]"));
        assert!(has_fixed_dims("x[3]"));
        assert!(has_fixed_dims("x[n][2]"));
        assert!(!has_fixed_dims("x[]"));
    }

    #[test]
    fn rejects_what_is_not_a_root_file() {
        let dir = std::env::temp_dir().join(format!("beaver-meta-{}", std::process::id()));
        std::fs::write(&dir, vec![b'x'; 100]).unwrap();
        let err = open_tree(dir.to_str().unwrap(), None).err().unwrap();
        std::fs::remove_file(&dir).unwrap();
        assert!(err.contains("not a ROOT file"), "{err}");
    }
}
