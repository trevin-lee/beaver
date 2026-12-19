//! Parallel decoder for ROOT TTree baskets: flat numeric and jagged numeric branches.
//!
//! uproot still opens the file and walks its metadata; for each branch it hands over where the
//! baskets are (`fBasketSeek`, `fBasketBytes`) and which entries each holds (`fBasketEntry`).
//! This module reads those byte ranges, parses each basket's key, decompresses it (ZLIB, LZ4,
//! ZSTD), byte-swaps the values and cuts out the requested entries, all baskets in parallel.
//!
//! The output is exactly uproot's (`tree.arrays`) for these branch types:
//! - flat: one big-endian value of 1, 2, 4 or 8 bytes per entry (`AsDtype`)
//! - jagged: per entry, `header_bytes` of header then big-endian values (`AsJagged(AsDtype)`):
//!   `std::vector<T>` (header 10) and counted C arrays `T[n]` (header 0)
//!
//! Values come back as unsigned integers of the item's width in native byte order; the caller
//! reinterprets them as the branch's dtype. Anything else is an error, and the caller reads
//! that branch with uproot instead: embedded baskets, XZ or the old ROOT compression,
//! baskets whose layout doesn't match what the branch metadata says.

use std::fs::File;

use rayon::prelude::*;

pub type Result<T> = std::result::Result<T, String>;

/// Where one branch's baskets are and how its entries are laid out.
pub struct BranchSpec {
    /// file offset of each basket's key
    pub seeks: Vec<i64>,
    /// size in bytes of each basket on disk, key included
    pub nbytes: Vec<i64>,
    /// first entry of each basket, then the total: one longer than `seeks`
    pub entries: Vec<i64>,
    /// bytes per value: 1, 2, 4 or 8
    pub itemsize: usize,
    pub jagged: bool,
    /// bytes to skip at the start of each entry of a jagged branch
    pub header_bytes: usize,
}

/// Decoded values, native byte order, as unsigned integers of the item's width.
pub enum Values {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
}

pub struct Column {
    pub values: Values,
    /// for jagged branches: `len + 1` offsets into `values`, starting at 0
    pub offsets: Option<Vec<i64>>,
}

/// One basket's share of the request, decoded.
struct Piece {
    /// values in native byte order
    bytes: Vec<u8>,
    /// values per entry (jagged branches only)
    counts: Vec<i64>,
}

fn be_i16(b: &[u8], at: usize) -> i64 {
    i16::from_be_bytes([b[at], b[at + 1]]) as i64
}

fn be_i32(b: &[u8], at: usize) -> i64 {
    i32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as i64
}

#[cfg(unix)]
pub(crate) fn read_at(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, offset)
}

#[cfg(windows)]
pub(crate) fn read_at(f: &File, buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        match f.seek_read(&mut buf[done..], offset) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                done += n;
                offset += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Decompress ROOT's framed blocks: each a 9-byte header (algorithm, method, 3-byte compressed
/// and uncompressed sizes, little-endian), plus an 8-byte xxhash64 checksum for LZ4.
pub fn decompress(src: &[u8], uncompressed: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; uncompressed];
    let (mut pos, mut filled) = (0usize, 0usize);
    while pos < src.len() {
        if src.len() - pos < 9 {
            return Err("truncated compression header".into());
        }
        let h = &src[pos..pos + 9];
        let c = h[3] as usize | (h[4] as usize) << 8 | (h[5] as usize) << 16;
        let u = h[6] as usize | (h[7] as usize) << 8 | (h[8] as usize) << 16;
        pos += 9;
        if c > src.len() - pos || u > uncompressed - filled {
            return Err("compressed block overruns the basket".into());
        }
        let block = &src[pos..pos + c];
        let dst = &mut out[filled..filled + u];
        let n = match &h[..2] {
            b"ZL" => {
                let mut d = flate2::Decompress::new(true);
                d.decompress(block, dst, flate2::FlushDecompress::Finish)
                    .map_err(|e| format!("zlib: {e}"))?;
                d.total_out() as usize
            }
            b"L4" => {
                if c < 8 {
                    return Err("truncated LZ4 block".into());
                }
                let want = u64::from_be_bytes(block[..8].try_into().unwrap());
                let data = &block[8..];
                if xxhash_rust::xxh64::xxh64(data, 0) != want {
                    return Err("LZ4 block checksum mismatch".into());
                }
                lz4_flex::block::decompress_into(data, dst).map_err(|e| format!("lz4: {e}"))?
            }
            b"ZS" => {
                zstd::bulk::decompress_to_buffer(block, dst).map_err(|e| format!("zstd: {e}"))?
            }
            other => {
                return Err(format!(
                    "unsupported compression {:?}",
                    String::from_utf8_lossy(other)
                ))
            }
        };
        if n != u {
            return Err(format!("block decompressed to {n} bytes, header says {u}"));
        }
        pos += c;
        filled += u;
    }
    if filled != uncompressed {
        return Err(format!(
            "basket decompressed to {filled} bytes, key says {uncompressed}"
        ));
    }
    Ok(out)
}

/// Copy big-endian values into native order.
fn swap_into(dst: &mut Vec<u8>, src: &[u8], itemsize: usize) {
    if cfg!(target_endian = "big") || itemsize == 1 {
        dst.extend_from_slice(src);
        return;
    }
    let start = dst.len();
    dst.extend_from_slice(src);
    for v in dst[start..].chunks_exact_mut(itemsize) {
        v.reverse();
    }
}

/// Read basket `k` of `spec` and decode its entries `lo..hi` (counted from the basket's first).
fn decode(f: &File, spec: &BranchSpec, k: usize, lo: usize, hi: usize) -> Result<Piece> {
    let nbytes = usize::try_from(spec.nbytes[k]).map_err(|_| "negative basket size")?;
    let seek = u64::try_from(spec.seeks[k]).map_err(|_| "negative basket seek")?;
    let mut buf = vec![0u8; nbytes];
    read_at(f, &mut buf, seek).map_err(|e| format!("reading basket at {seek}: {e}"))?;
    if nbytes < 18 {
        return Err("basket smaller than its key".into());
    }

    // TKey: fNbytes i32, fVersion i16, fObjlen i32, fDatime u32, fKeylen i16, ...; the TBasket's
    // own fields close the key: fVersion u16, fBufferSize, fNevBufSize, fNevBuf, fLast (i32), flag
    let key_nbytes = be_i32(&buf, 0);
    let objlen = be_i32(&buf, 6);
    let keylen = be_i16(&buf, 14);
    if key_nbytes as usize != nbytes || keylen < 19 || keylen as usize > nbytes || objlen < 0 {
        return Err("basket key does not match the branch metadata".into());
    }
    let kl = keylen as usize;
    let nevbuf = be_i32(&buf, kl - 9);
    let last = be_i32(&buf, kl - 5);
    let n_entries = (spec.entries[k + 1] - spec.entries[k]) as usize;
    if nevbuf < 0 || nevbuf as usize != n_entries {
        return Err("basket entry count does not match the branch metadata".into());
    }

    let payload = &buf[kl..];
    let objlen = objlen as usize;
    let decompressed;
    let raw: &[u8] = if payload.len() != objlen {
        decompressed = decompress(payload, objlen)?;
        &decompressed
    } else {
        payload
    };

    let border = last - keylen;
    if border < 0 || border as usize > raw.len() {
        return Err("basket fLast out of range".into());
    }
    let border = border as usize;
    let isz = spec.itemsize;
    let mut bytes = Vec::new();
    let mut counts = Vec::new();

    if !spec.jagged {
        let (a, b) = (lo * isz, hi * isz);
        if b > raw.len() {
            return Err("flat basket shorter than its entries".into());
        }
        swap_into(&mut bytes, &raw[a..b], isz);
        return Ok(Piece { bytes, counts });
    }

    // jagged: after `border` ROOT writes its entry-offset array: an i32 count, then fNevBuf + 1
    // big-endian i32 offsets from the key's start (the last is fLast). As uproot does: drop the
    // count, subtract fKeylen, and close the last entry at `border`
    let tail = &raw[border..];
    if !tail.len().is_multiple_of(4) || tail.len() / 4 != n_entries + 2 {
        return Err("jagged basket offset count does not match its entries".into());
    }
    let offset = |i: usize| -> i64 {
        if i == n_entries {
            border as i64
        } else {
            be_i32(tail, 4 * (i + 1)) - keylen
        }
    };
    let data = &raw[..border];
    counts.reserve(hi - lo);
    for i in lo..hi {
        let s = offset(i) + spec.header_bytes as i64;
        let e = offset(i + 1);
        if s < 0 || e < s || e as usize > data.len() || !((e - s) as usize).is_multiple_of(isz) {
            return Err("jagged entry out of range".into());
        }
        swap_into(&mut bytes, &data[s as usize..e as usize], isz);
        counts.push((e - s) / isz as i64);
    }
    Ok(Piece { bytes, counts })
}

fn typed<T: Copy + Default>(pieces: &[Piece], itemsize: usize) -> Vec<T> {
    debug_assert_eq!(std::mem::size_of::<T>(), itemsize);
    let n: usize = pieces.iter().map(|p| p.bytes.len() / itemsize).sum();
    let mut out = vec![T::default(); n];
    let mut at = 0usize;
    for p in pieces {
        let m = p.bytes.len() / itemsize;
        // SAFETY: `out` has room for n values; every T here is a plain integer, so any bytes are
        // a valid value, and src/dst don't overlap
        unsafe {
            std::ptr::copy_nonoverlapping(
                p.bytes.as_ptr(),
                out.as_mut_ptr().add(at) as *mut u8,
                p.bytes.len(),
            );
        }
        at += m;
    }
    out
}

fn check(spec: &BranchSpec) -> Result<()> {
    let nb = spec.seeks.len();
    if spec.nbytes.len() != nb || spec.entries.len() != nb + 1 {
        return Err("basket arrays have mismatched lengths".into());
    }
    if !matches!(spec.itemsize, 1 | 2 | 4 | 8) {
        return Err(format!("unsupported item size {}", spec.itemsize));
    }
    if spec.entries.windows(2).any(|w| w[1] < w[0]) || spec.entries.first().is_some_and(|&e| e != 0)
    {
        return Err("basket entry numbers are not increasing from 0".into());
    }
    Ok(())
}

/// One file's part of a read: its path, its branches' specs, and the entries to take.
pub struct Job {
    pub path: String,
    pub specs: Vec<BranchSpec>,
    pub start: i64,
    pub stop: i64,
}

/// Decode entries `start..stop` of each branch in `path`.
pub fn read(path: &str, specs: Vec<BranchSpec>, start: i64, stop: i64) -> Result<Vec<Column>> {
    read_many(&[Job {
        path: path.to_string(),
        specs,
        start,
        stop,
    }])
}

/// Decode several files' entries and concatenate them per branch, in job order, as if each file
/// were read alone and the results joined. Every job lists the same branches, in the same order,
/// with the same item size and layout. All baskets of all files are decoded in parallel.
pub fn read_many(jobs: &[Job]) -> Result<Vec<Column>> {
    let Some(first) = jobs.first() else {
        return Ok(Vec::new());
    };
    let nb = first.specs.len();
    for j in jobs {
        if j.specs.len() != nb {
            return Err("files list different numbers of branches".into());
        }
        if j.start < 0 || j.stop < j.start {
            return Err(format!(
                "{}: bad entry range {}..{}",
                j.path, j.start, j.stop
            ));
        }
        for (s, f) in j.specs.iter().zip(&first.specs) {
            check(s).map_err(|e| format!("{}: {e}", j.path))?;
            if s.itemsize != f.itemsize || s.jagged != f.jagged {
                return Err("a branch has a different type in different files".into());
            }
            if *s.entries.last().unwrap() < j.stop {
                return Err(format!(
                    "{}: branch has fewer entries than requested",
                    j.path
                ));
            }
        }
    }
    let files: Vec<File> = jobs
        .iter()
        .map(|j| File::open(&j.path).map_err(|e| format!("{}: {e}", j.path)))
        .collect::<Result<_>>()?;

    // one task per (branch, file, basket) overlapping the file's range, in output order
    let mut tasks = Vec::new();
    for b in 0..nb {
        for (f, j) in jobs.iter().enumerate() {
            let s = &j.specs[b];
            for k in 0..s.seeks.len() {
                let (bs, be) = (s.entries[k], s.entries[k + 1]);
                if be <= j.start || bs >= j.stop {
                    continue;
                }
                let lo = (j.start.max(bs) - bs) as usize;
                let hi = (j.stop.min(be) - bs) as usize;
                tasks.push((b, f, k, lo, hi));
            }
        }
    }
    let pieces: Vec<Piece> = tasks
        .par_iter()
        .map(|&(b, f, k, lo, hi)| {
            decode(&files[f], &jobs[f].specs[b], k, lo, hi)
                .map_err(|e| format!("{}: {e}", jobs[f].path))
        })
        .collect::<Result<_>>()?;

    let rows: i64 = jobs.iter().map(|j| j.stop - j.start).sum();
    let mut out = Vec::with_capacity(nb);
    let mut at = 0usize;
    for (b, s) in first.specs.iter().enumerate() {
        let n = tasks[at..].iter().take_while(|t| t.0 == b).count();
        let mine = &pieces[at..at + n];
        at += n;
        let values = match s.itemsize {
            1 => Values::U8(typed::<u8>(mine, 1)),
            2 => Values::U16(typed::<u16>(mine, 2)),
            4 => Values::U32(typed::<u32>(mine, 4)),
            _ => Values::U64(typed::<u64>(mine, 8)),
        };
        let offsets = s.jagged.then(|| {
            let mut o = Vec::with_capacity(rows as usize + 1);
            o.push(0i64);
            let mut acc = 0i64;
            for p in mine {
                for &c in &p.counts {
                    acc += c;
                    o.push(acc);
                }
            }
            o
        });
        out.push(Column { values, offsets });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(algo: &[u8; 2], payload: &[u8], u: usize) -> Vec<u8> {
        let c = payload.len();
        let mut h = vec![algo[0], algo[1], 1];
        h.extend_from_slice(&[(c & 0xff) as u8, (c >> 8 & 0xff) as u8, (c >> 16) as u8]);
        h.extend_from_slice(&[(u & 0xff) as u8, (u >> 8 & 0xff) as u8, (u >> 16) as u8]);
        h.extend_from_slice(payload);
        h
    }

    #[test]
    fn lz4_blocks_verify_their_checksum() {
        let data: Vec<u8> = (0..5000u32).flat_map(|i| (i % 97).to_be_bytes()).collect();
        let block = lz4_flex::block::compress(&data);
        let mut payload = xxhash_rust::xxh64::xxh64(&block, 0).to_be_bytes().to_vec();
        payload.extend_from_slice(&block);
        let framed = frame(b"L4", &payload, data.len());
        assert_eq!(decompress(&framed, data.len()).unwrap(), data);
        let mut bad = framed.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(decompress(&bad, data.len())
            .unwrap_err()
            .contains("checksum"));
    }

    #[test]
    fn several_blocks_concatenate() {
        let a: Vec<u8> = (0..300u16).flat_map(|i| i.to_be_bytes()).collect();
        let b: Vec<u8> = (0..200u16).map(|i| (i % 7) as u8).collect();
        let za = zstd::bulk::compress(&a, 3).unwrap();
        let mut zb = Vec::new();
        {
            use std::io::Write;
            let mut e = flate2::write::ZlibEncoder::new(&mut zb, flate2::Compression::default());
            e.write_all(&b).unwrap();
        }
        let mut framed = frame(b"ZS", &za, a.len());
        framed.extend(frame(b"ZL", &zb, b.len()));
        let want: Vec<u8> = a.iter().chain(&b).copied().collect();
        assert_eq!(decompress(&framed, want.len()).unwrap(), want);
    }

    #[test]
    fn unknown_compression_is_an_error() {
        let framed = frame(b"XZ", &[0; 4], 4);
        assert!(decompress(&framed, 4).unwrap_err().contains("unsupported"));
    }
}
