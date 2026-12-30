use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct GgufMeta {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub context_length: Option<u64>,
    pub block_count: Option<u64>,
    pub expert_count: Option<u64>,
    pub file_bytes: u64,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_string<R: Read + Seek>(r: &mut R) -> Result<String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        bail!("GGUF string too large: {len} bytes");
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_string<R: Read + Seek>(r: &mut R) -> Result<()> {
    let len = read_u64(r)?;
    if len > 256 * 1024 * 1024 {
        bail!("GGUF string skip too large: {len} bytes");
    }
    r.seek(SeekFrom::Current(len as i64))?;
    Ok(())
}

fn scalar_size(vtype: u32) -> Option<i64> {
    match vtype {
        0 | 1 | 7 => Some(1),  // uint8, int8, bool
        2 | 3 => Some(2),      // uint16, int16
        4 | 5 | 6 => Some(4),  // uint32, int32, float32
        10 | 11 | 12 => Some(8), // uint64, int64, float64
        _ => None,
    }
}

fn skip_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<()> {
    if let Some(sz) = scalar_size(vtype) {
        r.seek(SeekFrom::Current(sz))?;
        return Ok(());
    }
    match vtype {
        8 => skip_string(r),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(sz) = scalar_size(elem_type) {
                let bytes = count
                    .checked_mul(sz as u64)
                    .context("GGUF array byte length overflow")?;
                r.seek(SeekFrom::Current(bytes as i64))?;
            } else {
                for _ in 0..count {
                    skip_value(r, elem_type)?;
                }
            }
            Ok(())
        }
        other => bail!("Unsupported GGUF value type: {other}"),
    }
}

fn read_u64_like<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<u64>> {
    match vtype {
        0 => Ok(Some(read_u8(r)? as u64)),
        1 => Ok(Some(read_u8(r)? as i8 as i64 as u64)),
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(u16::from_le_bytes(b) as u64))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(i16::from_le_bytes(b) as i64 as u64))
        }
        4 => Ok(Some(read_u32(r)? as u64)),
        5 => {
            let v = read_u32(r)? as i32;
            Ok(if v >= 0 { Some(v as u64) } else { None })
        }
        10 => Ok(Some(read_u64(r)?)),
        11 => {
            let v = read_i64(r)?;
            Ok(if v >= 0 { Some(v as u64) } else { None })
        }
        _ => {
            skip_value(r, vtype)?;
            Ok(None)
        }
    }
}

pub fn inspect_gguf_header(path: &Path) -> Result<GgufMeta> {
    let f = File::open(path).with_context(|| format!("Cannot open GGUF: {}", path.display()))?;
    let file_bytes = f.metadata()?.len();
    let mut r = BufReader::with_capacity(64 * 1024, f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        bail!("Invalid GGUF magic in {}", path.display());
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        bail!("Unsupported GGUF version {version} in {}", path.display());
    }
    let tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut meta = GgufMeta {
        version,
        tensor_count,
        kv_count,
        file_bytes,
        ..Default::default()
    };

    // Pass 1: collect architecture, name, and architecture-scoped keys (we may see keys before or after general.architecture).
    let mut ctx_candidates: Vec<(String, u64)> = Vec::new();
    let mut blk_candidates: Vec<(String, u64)> = Vec::new();
    let mut exp_candidates: Vec<(String, u64)> = Vec::new();

    for _ in 0..kv_count {
        let key = read_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        if key == "general.architecture" && vtype == 8 {
            meta.architecture = Some(read_string(&mut r)?);
        } else if key == "general.name" && vtype == 8 {
            meta.name = Some(read_string(&mut r)?);
        } else if key.ends_with(".context_length") {
            if let Some(v) = read_u64_like(&mut r, vtype)? {
                ctx_candidates.push((key, v));
            }
        } else if key.ends_with(".block_count") {
            if let Some(v) = read_u64_like(&mut r, vtype)? {
                blk_candidates.push((key, v));
            }
        } else if key.ends_with(".expert_count") {
            if let Some(v) = read_u64_like(&mut r, vtype)? {
                exp_candidates.push((key, v));
            }
        } else {
            skip_value(&mut r, vtype)?;
        }
    }

    if let Some(ref arch) = meta.architecture {
        let ctx_k = format!("{arch}.context_length");
        let blk_k = format!("{arch}.block_count");
        let exp_k = format!("{arch}.expert_count");
        meta.context_length = ctx_candidates
            .iter()
            .find(|(k, _)| k == &ctx_k)
            .or_else(|| ctx_candidates.first())
            .map(|(_, v)| *v);
        meta.block_count = blk_candidates
            .iter()
            .find(|(k, _)| k == &blk_k)
            .or_else(|| blk_candidates.first())
            .map(|(_, v)| *v);
        meta.expert_count = exp_candidates
            .iter()
            .find(|(k, _)| k == &exp_k)
            .or_else(|| exp_candidates.first())
            .map(|(_, v)| *v);
    } else {
        meta.context_length = ctx_candidates.first().map(|(_, v)| *v);
        meta.block_count = blk_candidates.first().map(|(_, v)| *v);
        meta.expert_count = exp_candidates.first().map(|(_, v)| *v);
    }

    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_synthetic_gguf_v3() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let mut f = tmp.reopen().unwrap();
        let write_str = |f: &mut File, s: &str| {
            f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&12u64.to_le_bytes()).unwrap(); // tensors
        f.write_all(&4u64.to_le_bytes()).unwrap(); // kv count

        write_str(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, "qwen4exp");

        write_str(&mut f, "tokenizer.ggml.tokens");
        f.write_all(&9u32.to_le_bytes()).unwrap(); // array
        f.write_all(&8u32.to_le_bytes()).unwrap(); // of strings
        f.write_all(&2u64.to_le_bytes()).unwrap();
        write_str(&mut f, "hello");
        write_str(&mut f, "world");

        write_str(&mut f, "qwen4exp.context_length");
        f.write_all(&4u32.to_le_bytes()).unwrap(); // u32
        f.write_all(&524288u32.to_le_bytes()).unwrap();

        write_str(&mut f, "qwen4exp.expert_count");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&256u32.to_le_bytes()).unwrap();
        f.flush().unwrap();

        let m = inspect_gguf_header(tmp.path()).unwrap();
        assert_eq!(m.version, 3);
        assert_eq!(m.tensor_count, 12);
        assert_eq!(m.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(m.context_length, Some(524_288));
        assert_eq!(m.expert_count, Some(256));
    }

    #[test]
    fn parses_real_muse_glimmer_if_present() {
        let p = Path::new(r"C:\LLM\llama.cpp\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf");
        if !p.exists() {
            return;
        }
        let m = inspect_gguf_header(p).unwrap();
        assert!(m.architecture.is_some());
        assert!(m.block_count.unwrap_or(0) >= 40);
    }
}
