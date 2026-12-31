use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    MuseGlimmer,
    Qwen4Moe,
    QwenMoe,
    Dense,
    Other,
}

impl ModelFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelFamily::MuseGlimmer => "muse-glimmer",
            ModelFamily::Qwen4Moe => "qwen4-moe",
            ModelFamily::QwenMoe => "qwen-moe",
            ModelFamily::Dense => "dense",
            ModelFamily::Other => "other",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecommendedProfile {
    pub family: ModelFamily,
    pub spec_type: Option<&'static str>,
    pub prefill_bits: u32,
    pub eom_guard: bool,
    pub lazy_mmproj: bool,
}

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
    pub expert_used_count: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub embedding_length: Option<u64>,
    pub file_bytes: u64,
}

impl GgufMeta {
    pub fn family(&self) -> ModelFamily {
        let arch = self.architecture.as_deref().unwrap_or("").to_ascii_lowercase();
        let name = self.name.as_deref().unwrap_or("").to_ascii_lowercase();
        if arch.contains("muse") || arch.contains("glimmer") || name.contains("muse-glimmer") || name.contains("muse glimmer") {
            ModelFamily::MuseGlimmer
        } else if arch.contains("qwen4") || name.contains("qwen4") {
            ModelFamily::Qwen4Moe
        } else if (arch.contains("qwen") && arch.contains("moe")) || (arch.contains("qwen") && self.expert_count.unwrap_or(0) > 1) {
            ModelFamily::QwenMoe
        } else if self.expert_count.unwrap_or(0) <= 1 && !arch.is_empty() {
            ModelFamily::Dense
        } else {
            ModelFamily::Other
        }
    }

    pub fn recommended_profile(&self) -> RecommendedProfile {
        let family = self.family();
        match family {
            ModelFamily::MuseGlimmer => RecommendedProfile {
                family,
                spec_type: Some("draft-dflash"),
                prefill_bits: 8,
                eom_guard: true,
                lazy_mmproj: true,
            },
            ModelFamily::Qwen4Moe | ModelFamily::QwenMoe => RecommendedProfile {
                family,
                spec_type: None,
                prefill_bits: 8,
                eom_guard: false,
                lazy_mmproj: true,
            },
            _ => RecommendedProfile {
                family,
                spec_type: None,
                prefill_bits: 4,
                eom_guard: false,
                lazy_mmproj: true,
            },
        }
    }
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
    let mut exp_used_candidates: Vec<(String, u64)> = Vec::new();
    let mut head_candidates: Vec<(String, u64)> = Vec::new();
    let mut head_kv_candidates: Vec<(String, u64)> = Vec::new();
    let mut embd_candidates: Vec<(String, u64)> = Vec::new();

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
        } else if key.ends_with(".expert_used_count") {
            if let Some(v) = read_u64_like(&mut r, vtype)? {
                exp_used_candidates.push((key, v));
            }
        } else if key.ends_with(".attention.head_count_kv") {
            if let Some(v) = read_u64_like(&mut r, vtype)? {
                head_kv_candidates.push((key, v));
            }
        } else if key.ends_with(".attention.head_count") {
            if let Some(v) = read_u64_like(&mut r, vtype)? {
                head_candidates.push((key, v));
            }
        } else if key.ends_with(".embedding_length") {
            if let Some(v) = read_u64_like(&mut r, vtype)? {
                embd_candidates.push((key, v));
            }
        } else {
            skip_value(&mut r, vtype)?;
        }
    }

    let pick = |cands: &[(String, u64)], suffix: &str| -> Option<u64> {
        if let Some(ref arch) = meta.architecture {
            let exact = format!("{arch}{suffix}");
            if let Some((_, v)) = cands.iter().find(|(k, _)| k == &exact) {
                return Some(*v);
            }
        }
        cands.first().map(|(_, v)| *v)
    };
    meta.context_length = pick(&ctx_candidates, ".context_length");
    meta.block_count = pick(&blk_candidates, ".block_count");
    meta.expert_count = pick(&exp_candidates, ".expert_count");
    meta.expert_used_count = pick(&exp_used_candidates, ".expert_used_count");
    meta.head_count = pick(&head_candidates, ".attention.head_count");
    meta.head_count_kv = pick(&head_kv_candidates, ".attention.head_count_kv");
    meta.embedding_length = pick(&embd_candidates, ".embedding_length");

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
        assert_eq!(m.family(), ModelFamily::Qwen4Moe);
        assert_eq!(m.recommended_profile().prefill_bits, 8);
    }

    #[test]
    fn family_detection_muse_glimmer() {
        let m = GgufMeta {
            architecture: Some("muse_glimmer".into()),
            ..Default::default()
        };
        assert_eq!(m.family(), ModelFamily::MuseGlimmer);
        let p = m.recommended_profile();
        assert!(p.eom_guard);
        assert!(p.lazy_mmproj);
        assert_eq!(p.spec_type, Some("draft-dflash"));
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
