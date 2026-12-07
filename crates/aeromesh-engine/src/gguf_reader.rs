//! Shared, bounds-checked GGUF metadata reader.
//!
//! Both the zero-copy slice loader and the disk slicer parse the same metadata
//! tables. This module centralises the limits so a hostile file cannot drive
//! unbounded allocations or copies through either entry point.

use anyhow::{bail, ensure, Context, Result};
use std::ops::Range;

pub(crate) const GGUF_HEADER_SIZE: usize = 24;
pub(crate) const MAX_METADATA_WINDOW_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_METADATA_ALLOC_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_TABLE_ENTRIES: u64 = 65_536;
pub(crate) const MAX_STRING_BYTES: u64 = 64 * 1024;
pub(crate) const MAX_TENSOR_DIMS: usize = 8;
pub(crate) const MAX_ARRAY_ELEMENTS: u64 = 1_000_000;
pub(crate) const MAX_ARRAY_NESTING: usize = 8;

/// Minimum encoded bytes for one KV entry: key length, value type, and a
/// single-byte scalar value.
const MIN_KV_BYTES: u64 = 8 + 4 + 1;
/// Minimum encoded bytes for one tensor descriptor: name length, rank, type,
/// and offset. Zero dimensions are legal in this minimum calculation.
const MIN_TENSOR_BYTES: u64 = 8 + 4 + 4 + 8;
/// Minimum encoded bytes for an array element that is itself an array:
/// element type plus element count.
const MIN_NESTED_ARRAY_BYTES: u64 = 4 + 8;
/// A string array element always carries an eight-byte length prefix.
const MIN_STRING_ARRAY_BYTES: u64 = 8;

#[derive(Debug, Clone, Copy)]
pub(crate) struct GgufLimits {
    pub metadata_window_bytes: usize,
    pub metadata_alloc_bytes: usize,
    pub max_entries: u64,
    pub max_string_bytes: u64,
    pub max_dims: usize,
    pub max_array_elements: u64,
    pub max_array_nesting: usize,
}

impl Default for GgufLimits {
    fn default() -> Self {
        Self {
            metadata_window_bytes: MAX_METADATA_WINDOW_BYTES,
            metadata_alloc_bytes: MAX_METADATA_ALLOC_BYTES,
            max_entries: MAX_TABLE_ENTRIES,
            max_string_bytes: MAX_STRING_BYTES,
            max_dims: MAX_TENSOR_DIMS,
            max_array_elements: MAX_ARRAY_ELEMENTS,
            max_array_nesting: MAX_ARRAY_NESTING,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
}

/// One metadata entry. `value` is the validated encoded value bytes, borrowed
/// directly from the mapped file so the slicer can copy them without an
/// intermediate owned buffer.
#[derive(Debug)]
pub(crate) struct GgufKv<'a> {
    pub key: String,
    pub val_type: u32,
    pub value: &'a [u8],
}

#[derive(Debug, Clone)]
pub(crate) struct GgufTensorMeta {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub size_bytes: u64,
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct MetadataBudgetStats {
    pub peak: usize,
    pub reservations: usize,
}

struct MetadataBudget {
    limit: usize,
    charged: usize,
    peak: usize,
    reservations: usize,
}

impl MetadataBudget {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            charged: 0,
            peak: 0,
            reservations: 0,
        }
    }

    fn charge(&mut self, bytes: usize, what: &str) -> Result<()> {
        let next = self
            .charged
            .checked_add(bytes)
            .context("GGUF metadata budget overflow")?;
        ensure!(
            next <= self.limit,
            "GGUF metadata allocation budget exceeded while reserving {} ({} + {} > {} bytes)",
            what,
            self.charged,
            bytes,
            self.limit
        );
        self.charged = next;
        self.peak = self.peak.max(next);
        self.reservations = self.reservations.saturating_add(1);
        Ok(())
    }

    #[cfg(test)]
    fn stats(&self) -> MetadataBudgetStats {
        MetadataBudgetStats {
            peak: self.peak,
            reservations: self.reservations,
        }
    }
}

pub(crate) struct GgufReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    metadata_end: usize,
    limits: GgufLimits,
    header: GgufHeader,
    kv_remaining: u64,
    tensor_remaining: u64,
    budget: MetadataBudget,
}

impl<'a> GgufReader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Result<Self> {
        Self::with_limits(bytes, GgufLimits::default())
    }

    /// Opens a reader with caller-supplied limits. Tests use this to exercise
    /// the budget with tiny values.
    pub(crate) fn with_limits(bytes: &'a [u8], limits: GgufLimits) -> Result<Self> {
        ensure!(
            bytes.len() >= GGUF_HEADER_SIZE,
            "GGUF file is truncated before the metadata header"
        );
        ensure!(&bytes[0..4] == b"GGUF", "Invalid GGUF magic bytes");

        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        ensure!(
            version == 2 || version == 3,
            "Unsupported GGUF version: {}",
            version
        );

        let tensor_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let kv_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        ensure!(
            tensor_count <= limits.max_entries,
            "GGUF tensor count {} exceeds maximum allowed ({})",
            tensor_count,
            limits.max_entries
        );
        ensure!(
            kv_count <= limits.max_entries,
            "GGUF metadata entry count {} exceeds maximum allowed ({})",
            kv_count,
            limits.max_entries
        );

        let metadata_end = bytes.len().min(
            GGUF_HEADER_SIZE
                .checked_add(limits.metadata_window_bytes)
                .context("GGUF metadata window overflow")?,
        );

        let minimum = kv_count
            .checked_mul(MIN_KV_BYTES)
            .and_then(|v| {
                tensor_count
                    .checked_mul(MIN_TENSOR_BYTES)
                    .and_then(|t| v.checked_add(t))
            })
            .context("GGUF metadata table size overflow")?;
        let available = (metadata_end - GGUF_HEADER_SIZE) as u64;
        ensure!(
            minimum <= available,
            "GGUF metadata tables require at least {} bytes but only {} remain in the metadata window",
            minimum,
            available
        );

        Ok(Self {
            bytes,
            pos: GGUF_HEADER_SIZE,
            metadata_end,
            limits,
            header: GgufHeader {
                version,
                tensor_count,
                kv_count,
            },
            kv_remaining: kv_count,
            tensor_remaining: tensor_count,
            budget: MetadataBudget::new(limits.metadata_alloc_bytes),
        })
    }

    pub(crate) fn header(&self) -> GgufHeader {
        self.header
    }

    #[cfg(test)]
    pub(crate) fn budget_stats(&self) -> MetadataBudgetStats {
        self.budget.stats()
    }

    /// Charges an allocation performed by a caller while materialising this
    /// reader's metadata (for example a lookup index or a second descriptor
    /// table).
    pub(crate) fn charge_metadata(&mut self, bytes: usize, what: &str) -> Result<()> {
        self.budget.charge(bytes, what)
    }

    pub(crate) fn next_kv(&mut self) -> Result<GgufKv<'a>> {
        ensure!(
            self.kv_remaining > 0,
            "GGUF metadata table has no remaining entries"
        );

        let key = self.read_string("metadata key")?;
        let val_type = self.read_u32()?;
        let start = self.pos;
        self.skip_value(val_type, 0)?;
        let end = self.pos;
        self.kv_remaining -= 1;

        Ok(GgufKv {
            key,
            val_type,
            value: &self.bytes[start..end],
        })
    }

    /// Rechecks the tensor table against the bytes left after the KV table.
    pub(crate) fn finish_kv_table(&mut self) -> Result<()> {
        ensure!(
            self.kv_remaining == 0,
            "GGUF metadata table ended with {} entries unread",
            self.kv_remaining
        );
        let minimum = self
            .tensor_remaining
            .checked_mul(MIN_TENSOR_BYTES)
            .context("GGUF tensor table size overflow")?;
        let remaining = self.metadata_end.saturating_sub(self.pos) as u64;
        ensure!(
            minimum <= remaining,
            "GGUF tensor table requires at least {} bytes but only {} remain after the metadata table",
            minimum,
            remaining
        );
        Ok(())
    }

    pub(crate) fn next_tensor(&mut self) -> Result<GgufTensorMeta> {
        ensure!(
            self.tensor_remaining > 0,
            "GGUF tensor table has no remaining entries"
        );

        let name = self.read_string("tensor name")?;
        let rank_raw = self.read_u32()?;
        let rank = usize::try_from(rank_raw).context("GGUF tensor rank does not fit usize")?;
        ensure!(
            rank <= self.limits.max_dims,
            "GGUF tensor '{}' rank {} exceeds limit ({})",
            name,
            rank,
            self.limits.max_dims
        );

        let mut scratch = [0u64; MAX_TENSOR_DIMS];
        for slot in scratch.iter_mut().take(rank) {
            *slot = self.read_u64()?;
        }
        let ggml_type = self.read_u32()?;
        let offset = self.read_u64()?;

        let size_bytes =
            crate::gguf_slicer::ggml_tensor_size_bytes_checked(ggml_type, &scratch[..rank])
                .with_context(|| format!("Invalid shape for GGUF tensor '{}'", name))?;

        self.budget.charge(
            rank.checked_mul(std::mem::size_of::<u64>())
                .context("GGUF tensor shape size overflow")?,
            "tensor shape",
        )?;
        let mut dimensions = Vec::new();
        dimensions
            .try_reserve_exact(rank)
            .context("Failed to reserve GGUF tensor dimensions")?;
        dimensions.extend_from_slice(&scratch[..rank]);

        self.tensor_remaining -= 1;
        Ok(GgufTensorMeta {
            name,
            dimensions,
            ggml_type,
            offset,
            size_bytes,
        })
    }

    /// Validates alignment and returns the absolute data-section start.
    pub(crate) fn finish_metadata(&mut self, alignment: u64) -> Result<u64> {
        ensure!(
            self.kv_remaining == 0 && self.tensor_remaining == 0,
            "GGUF metadata ended before both tables were fully read"
        );
        ensure!(
            alignment > 0 && alignment.is_power_of_two(),
            "GGUF alignment {} must be a non-zero power of two",
            alignment
        );

        let header_end = u64::try_from(self.pos).context("GGUF metadata end does not fit u64")?;
        let pad = (alignment - (header_end % alignment)) % alignment;
        let data_start = header_end
            .checked_add(pad)
            .context("GGUF data-section offset overflow")?;
        ensure!(
            data_start <= self.bytes.len() as u64,
            "GGUF data section starts past end of file"
        );
        Ok(data_start)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let bytes = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("GGUF metadata offset overflow")?;
        ensure!(
            end <= self.metadata_end,
            "GGUF metadata is truncated: need {} bytes at offset {}, metadata window ends at {}",
            len,
            self.pos,
            self.metadata_end
        );
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn advance(&mut self, len: usize) -> Result<()> {
        self.read_bytes(len).map(|_| ())
    }

    fn ensure_remaining(&self, len: usize) -> Result<()> {
        let end = self
            .pos
            .checked_add(len)
            .context("GGUF metadata offset overflow")?;
        ensure!(
            end <= self.metadata_end,
            "GGUF metadata is truncated: need at least {} bytes at offset {}, metadata window ends at {}",
            len,
            self.pos,
            self.metadata_end
        );
        Ok(())
    }

    fn read_string(&mut self, what: &str) -> Result<String> {
        let raw_len = self.read_u64()?;
        ensure!(
            raw_len <= self.limits.max_string_bytes,
            "GGUF {} length {} exceeds maximum allowed ({} bytes)",
            what,
            raw_len,
            self.limits.max_string_bytes
        );
        let len = usize::try_from(raw_len).context("GGUF string length does not fit usize")?;
        let bytes = self.read_bytes(len)?;
        self.budget.charge(len, what)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_value(&mut self, val_type: u32, depth: usize) -> Result<()> {
        match val_type {
            0 | 1 | 7 => self.advance(1)?,
            2 | 3 => self.advance(2)?,
            4..=6 => self.advance(4)?,
            8 => {
                let raw_len = self.read_u64()?;
                ensure!(
                    raw_len <= self.limits.max_string_bytes,
                    "GGUF string length {} exceeds maximum allowed ({} bytes)",
                    raw_len,
                    self.limits.max_string_bytes
                );
                let len =
                    usize::try_from(raw_len).context("GGUF string length does not fit usize")?;
                self.advance(len)?;
            }
            9 => {
                ensure!(
                    depth < self.limits.max_array_nesting,
                    "GGUF array nesting exceeds limit ({})",
                    self.limits.max_array_nesting
                );
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                ensure!(
                    count <= self.limits.max_array_elements,
                    "GGUF array count {} exceeds maximum safe limit ({})",
                    count,
                    self.limits.max_array_elements
                );
                let count =
                    usize::try_from(count).context("GGUF array count does not fit usize")?;

                if let Some(width) = fixed_width(elem_type) {
                    let bytes = count
                        .checked_mul(width)
                        .context("GGUF fixed-width array size overflow")?;
                    self.advance(bytes)?;
                } else if elem_type == 8 {
                    let minimum = count
                        .checked_mul(MIN_STRING_ARRAY_BYTES as usize)
                        .context("GGUF string array size overflow")?;
                    self.ensure_remaining(minimum)?;
                    for _ in 0..count {
                        let raw_len = self.read_u64()?;
                        ensure!(
                            raw_len <= self.limits.max_string_bytes,
                            "GGUF string length {} exceeds maximum allowed ({} bytes)",
                            raw_len,
                            self.limits.max_string_bytes
                        );
                        let len = usize::try_from(raw_len)
                            .context("GGUF string length does not fit usize")?;
                        self.advance(len)?;
                    }
                } else if elem_type == 9 {
                    let minimum = count
                        .checked_mul(MIN_NESTED_ARRAY_BYTES as usize)
                        .context("GGUF nested array size overflow")?;
                    self.ensure_remaining(minimum)?;
                    for _ in 0..count {
                        self.skip_value(9, depth + 1)?;
                    }
                } else {
                    bail!("Unknown GGUF array element type: {}", elem_type);
                }
            }
            10..=12 => self.advance(8)?,
            _ => bail!("Unknown GGUF value type: {}", val_type),
        }
        Ok(())
    }
}

fn fixed_width(val_type: u32) -> Option<usize> {
    match val_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Computes a tensor's absolute byte range with checked arithmetic.
pub(crate) fn checked_tensor_range(
    file_len: usize,
    data_start: u64,
    offset: u64,
    size_bytes: u64,
) -> Result<Range<usize>> {
    let start = data_start
        .checked_add(offset)
        .context("GGUF tensor start offset overflow")?;
    let end = start
        .checked_add(size_bytes)
        .context("GGUF tensor end offset overflow")?;
    ensure!(
        end <= file_len as u64,
        "GGUF tensor range {}..{} exceeds file size {}",
        start,
        end,
        file_len
    );
    let start = usize::try_from(start).context("GGUF tensor start does not fit usize")?;
    let end = usize::try_from(end).context("GGUF tensor end does not fit usize")?;
    Ok(start..end)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::io::Write;
    use std::path::Path;

    pub(crate) fn enc_u32(value: u32) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    pub(crate) fn enc_u64(value: u64) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    pub(crate) fn enc_string(value: &str) -> Vec<u8> {
        let mut out = enc_u64(value.len() as u64);
        out.extend_from_slice(value.as_bytes());
        out
    }

    /// Builds synthetic GGUF files for bounds and round-trip tests.
    pub(crate) struct GgufBuilder {
        version: u32,
        alignment: u64,
        kvs: Vec<u8>,
        kv_count: u64,
        tensors: Vec<u8>,
        tensor_count: u64,
        data: Vec<u8>,
    }

    impl GgufBuilder {
        pub(crate) fn new(version: u32) -> Self {
            Self {
                version,
                alignment: 32,
                kvs: Vec::new(),
                kv_count: 0,
                tensors: Vec::new(),
                tensor_count: 0,
                data: Vec::new(),
            }
        }

        pub(crate) fn kv_string(&mut self, key: &str, value: &str) -> &mut Self {
            self.kv_raw(key, 8, &enc_string(value))
        }

        pub(crate) fn kv_u32(&mut self, key: &str, value: u32) -> &mut Self {
            self.kv_raw(key, 4, &enc_u32(value))
        }

        pub(crate) fn kv_raw(&mut self, key: &str, val_type: u32, encoded: &[u8]) -> &mut Self {
            self.kvs.extend_from_slice(&enc_string(key));
            self.kvs.extend_from_slice(&enc_u32(val_type));
            self.kvs.extend_from_slice(encoded);
            self.kv_count += 1;
            self
        }

        pub(crate) fn tensor(
            &mut self,
            name: &str,
            dims: &[u64],
            ggml_type: u32,
            offset: u64,
        ) -> &mut Self {
            self.tensors.extend_from_slice(&enc_string(name));
            self.tensors.extend_from_slice(&enc_u32(dims.len() as u32));
            for dim in dims {
                self.tensors.extend_from_slice(&enc_u64(*dim));
            }
            self.tensors.extend_from_slice(&enc_u32(ggml_type));
            self.tensors.extend_from_slice(&enc_u64(offset));
            self.tensor_count += 1;
            self
        }

        pub(crate) fn data(&mut self, bytes: &[u8]) -> &mut Self {
            self.data.extend_from_slice(bytes);
            self
        }

        pub(crate) fn build(&self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&self.version.to_le_bytes());
            out.extend_from_slice(&self.tensor_count.to_le_bytes());
            out.extend_from_slice(&self.kv_count.to_le_bytes());
            out.extend_from_slice(&self.kvs);
            out.extend_from_slice(&self.tensors);
            if self.alignment > 0 {
                let pad = ((self.alignment - (out.len() as u64 % self.alignment)) % self.alignment)
                    as usize;
                out.resize(out.len() + pad, 0);
            }
            out.extend_from_slice(&self.data);
            out
        }

        pub(crate) fn write_to(&self, path: &Path) -> Result<()> {
            let mut file = std::fs::File::create(path)?;
            file.write_all(&self.build())?;
            Ok(())
        }
    }

    /// A valid model with one Q8_0 tensor per layer plus a real output norm and
    /// a passthrough KV entry.
    pub(crate) fn quantized_model(version: u32) -> GgufBuilder {
        let mut builder = GgufBuilder::new(version);
        builder.kv_string("general.architecture", "llama");
        builder.kv_string("general.name", "bounds-fixture");
        builder.kv_u32("general.alignment", 32);
        builder.kv_u32("llama.block_count", 2);
        builder.kv_u32("llama.embedding_length", 8);
        // Q8_0: 32 values per block, 34 bytes per block. 32x2 = 2 blocks.
        builder.tensor("blk.0.attn_q.weight", &[32, 2], 8, 0);
        builder.tensor("blk.1.attn_q.weight", &[32, 2], 8, 68);
        builder.tensor("output_norm.weight", &[8], 0, 136);
        let mut q8 = vec![0u8; 68];
        for (i, byte) in q8.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let mut q8_second = vec![0u8; 68];
        for (i, byte) in q8_second.iter_mut().enumerate() {
            *byte = (i % 97 + 7) as u8;
        }
        let mut norm = vec![0u8; 32];
        for (i, chunk) in norm.chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&(2.75f32 + i as f32).to_le_bytes());
        }
        builder.data(&q8);
        builder.data(&q8_second);
        builder.data(&norm);
        builder
    }

    /// Looks up a string-valued metadata entry in a complete GGUF file.
    pub(crate) fn kv_string_value(bytes: &[u8], key: &str) -> Result<Option<String>> {
        let mut reader = GgufReader::new(bytes)?;
        let header = reader.header();
        let mut found = None;
        for _ in 0..header.kv_count {
            let kv = reader.next_kv()?;
            if kv.key == key && kv.val_type == 8 {
                found = Some(kv_string(kv.value)?);
            }
        }
        Ok(found)
    }
}

/// Reads a little-endian `u32` from a validated encoded KV value.
pub(crate) fn kv_u32(value: &[u8]) -> Result<u32> {
    ensure!(
        value.len() >= 4,
        "GGUF value is too short for uint32 ({} bytes)",
        value.len()
    );
    Ok(u32::from_le_bytes([value[0], value[1], value[2], value[3]]))
}

/// Reads a little-endian `u64` from a validated encoded KV value.
pub(crate) fn kv_u64(value: &[u8]) -> Result<u64> {
    ensure!(
        value.len() >= 8,
        "GGUF value is too short for uint64 ({} bytes)",
        value.len()
    );
    Ok(u64::from_le_bytes([
        value[0], value[1], value[2], value[3], value[4], value[5], value[6], value[7],
    ]))
}

/// Reads a string from a validated encoded KV value (length prefix + bytes).
pub(crate) fn kv_string(value: &[u8]) -> Result<String> {
    let raw_len = kv_u64(value)?;
    ensure!(
        raw_len <= MAX_STRING_BYTES,
        "GGUF string length {} exceeds maximum allowed ({} bytes)",
        raw_len,
        MAX_STRING_BYTES
    );
    let len = usize::try_from(raw_len).context("GGUF string length does not fit usize")?;
    let end = 8usize
        .checked_add(len)
        .context("GGUF string length overflow")?;
    ensure!(
        value.len() >= end,
        "GGUF string value is truncated (need {} bytes, have {})",
        end,
        value.len()
    );
    Ok(String::from_utf8_lossy(&value[8..end]).into_owned())
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    fn raw_file(
        version: u32,
        tensor_count: u64,
        kv_count: u64,
        kvs: &[u8],
        tensors: &[u8],
        trailer: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&tensor_count.to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(kvs);
        out.extend_from_slice(tensors);
        out.extend_from_slice(trailer);
        out
    }

    fn parse_all(bytes: &[u8], budget: usize) -> Result<MetadataBudgetStats> {
        let mut reader = GgufReader::with_limits(
            bytes,
            GgufLimits {
                metadata_alloc_bytes: budget,
                ..GgufLimits::default()
            },
        )?;
        let header = reader.header();
        for _ in 0..header.kv_count {
            reader.next_kv()?;
        }
        reader.finish_kv_table()?;
        for _ in 0..header.tensor_count {
            reader.next_tensor()?;
        }
        reader.finish_metadata(32)?;
        Ok(reader.budget_stats())
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_oversized_table_counts() {
        let bytes = quantized_model(3).build();

        let mut huge_tensor_count = bytes.clone();
        huge_tensor_count[8..16].copy_from_slice(&(MAX_TABLE_ENTRIES + 1).to_le_bytes());
        let err = GgufReader::new(&huge_tensor_count)
            .err()
            .expect("oversized tensor count must be rejected")
            .to_string();
        assert!(err.contains("tensor count"), "{err}");

        let mut huge_kv_count = bytes;
        huge_kv_count[16..24].copy_from_slice(&(MAX_TABLE_ENTRIES + 1).to_le_bytes());
        let err = GgufReader::new(&huge_kv_count)
            .err()
            .expect("oversized metadata count must be rejected")
            .to_string();
        assert!(err.contains("metadata entry count"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_inconsistent_table_counts() {
        let mut bytes = quantized_model(3).build();
        bytes[8..16].copy_from_slice(&MAX_TABLE_ENTRIES.to_le_bytes());
        bytes[16..24].copy_from_slice(&MAX_TABLE_ENTRIES.to_le_bytes());

        let err = GgufReader::new(&bytes)
            .err()
            .expect("inconsistent table counts must be rejected")
            .to_string();
        assert!(err.contains("require at least"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_budget_before_reservation() {
        let mut builder = GgufBuilder::new(3);
        builder.kv_string("general.name", "some-name");
        let bytes = builder.build();

        let mut reader = GgufReader::with_limits(
            &bytes,
            GgufLimits {
                metadata_alloc_bytes: 0,
                ..GgufLimits::default()
            },
        )
        .unwrap();

        let err = format!("{:#}", reader.next_kv().unwrap_err());
        assert!(err.contains("budget exceeded"), "{err}");
        assert_eq!(reader.budget_stats().reservations, 0);
    }

    #[test]
    fn test_gguf_metadata_bounds_budget_peak_matches_valid_fixture() {
        let bytes = quantized_model(3).build();

        let peak = parse_all(&bytes, 1024 * 1024).unwrap().peak;
        assert!(peak > 0);
        assert!(parse_all(&bytes, peak).is_ok());
        assert!(parse_all(&bytes, peak - 1).is_err());
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_truncated_value() {
        let mut kv = enc_string("k");
        kv.extend_from_slice(&enc_u32(8));
        kv.extend_from_slice(&enc_u64(100));
        let bytes = raw_file(3, 0, 1, &kv, &[], &[]);

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.next_kv().unwrap_err());
        assert!(err.contains("truncated"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_invalid_array_length() {
        let mut encoded = enc_u32(4);
        encoded.extend_from_slice(&enc_u64(MAX_ARRAY_ELEMENTS + 1));
        let mut kv = enc_string("array");
        kv.extend_from_slice(&enc_u32(9));
        kv.extend_from_slice(&encoded);
        let bytes = raw_file(3, 0, 1, &kv, &[], &[]);

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.next_kv().unwrap_err());
        assert!(err.contains("array count"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_excessive_array_nesting() {
        let mut encoded = Vec::new();
        for _ in 0..=MAX_ARRAY_NESTING {
            encoded.extend_from_slice(&enc_u32(9));
            encoded.extend_from_slice(&enc_u64(1));
        }
        let mut kv = enc_string("nested");
        kv.extend_from_slice(&enc_u32(9));
        kv.extend_from_slice(&encoded);
        let bytes = raw_file(3, 0, 1, &kv, &[], &[]);

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.next_kv().unwrap_err());
        assert!(err.contains("nesting"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_incomplete_tensor_shape() {
        let mut tensors = enc_string("t");
        tensors.extend_from_slice(&enc_u32(2));
        tensors.extend_from_slice(&enc_u64(32));
        // Three filler bytes bring the encoded table up to the minimum size
        // while leaving the second dimension truncated.
        let bytes = raw_file(3, 1, 0, &[], &tensors, &[0u8; 3]);

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.next_tensor().unwrap_err());
        assert!(err.contains("truncated"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_shape_product_overflow() {
        let mut builder = GgufBuilder::new(3);
        builder.tensor("overflow.weight", &[u64::MAX, 2], 0, 0);
        let bytes = builder.build();

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.next_tensor().unwrap_err());
        assert!(err.contains("shape product overflow"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_misaligned_quantized_row() {
        let mut builder = GgufBuilder::new(3);
        builder.tensor("q8.weight", &[16], 8, 0);
        let bytes = builder.build();

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.next_tensor().unwrap_err());
        assert!(err.contains("multiple of block width"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_invalid_alignment() {
        let bytes = GgufBuilder::new(3).build();

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.finish_metadata(0).unwrap_err());
        assert!(err.contains("non-zero power of two"), "{err}");

        let mut reader = GgufReader::new(&bytes).unwrap();
        let err = format!("{:#}", reader.finish_metadata(3).unwrap_err());
        assert!(err.contains("non-zero power of two"), "{err}");
    }

    #[test]
    fn test_gguf_metadata_bounds_rejects_tensor_range_past_eof() {
        assert_eq!(checked_tensor_range(100, 32, 8, 8).unwrap(), 40..48);
        assert!(checked_tensor_range(100, 32, 64, 8).is_err());
        assert!(checked_tensor_range(100, 32, u64::MAX, 8).is_err());
        assert!(checked_tensor_range(100, u64::MAX, u64::MAX, 8).is_err());
    }
}
