//! The frame embeddings of one media file as bytes (for the disk cache): a small header, the frame
//! times (f32 seconds) and the vectors as f16. Decoding checks every length, so a damaged or
//! hostile file is `None`, never a panic or a huge allocation.

use half::f16;

const MAGIC: &[u8; 4] = b"CTMV";
/// Format version; a different one is a miss.
pub const VERSION: u32 = 1;
/// Most frames of one file (the job refuses longer media).
pub const MAX_FRAMES: usize = 50_000;
/// Widest embedding accepted.
pub const MAX_DIM: usize = 4_096;
const HEADER: usize = 4 + 4 + 4 + 4 + 8;

/// The embeddings of the sampled frames of a file.
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    pub dim: usize,
    /// Seconds of the file, increasing.
    pub times: Vec<f64>,
    /// `times.len() * dim` numbers.
    pub vectors: Vec<f32>,
    pub duration_s: f64,
}

impl Embeddings {
    pub fn sound(&self) -> bool {
        self.dim > 0
            && self.dim <= MAX_DIM
            && self.times.len() <= MAX_FRAMES
            && self.vectors.len() == self.times.len() * self.dim
            && self.duration_s.is_finite()
            && self.times.iter().all(|t| t.is_finite())
            && self.vectors.iter().all(|v| v.is_finite())
    }

    pub fn encode(&self) -> Option<Vec<u8>> {
        if !self.sound() {
            return None;
        }
        let mut out = Vec::with_capacity(HEADER + self.times.len() * 4 + self.vectors.len() * 2);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&u32::try_from(self.dim).ok()?.to_le_bytes());
        out.extend_from_slice(&u32::try_from(self.times.len()).ok()?.to_le_bytes());
        out.extend_from_slice(&self.duration_s.to_le_bytes());
        for &t in &self.times {
            out.extend_from_slice(&(t as f32).to_le_bytes());
        }
        for &v in &self.vectors {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        Some(out)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let head = bytes.get(..HEADER)?;
        let u32_at = |o: usize| head.get(o..o + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
        if head.get(..4)? != MAGIC || u32_at(4)? != VERSION {
            return None;
        }
        let dim = usize::try_from(u32_at(8)?).ok()?;
        let n = usize::try_from(u32_at(12)?).ok()?;
        if dim == 0 || dim > MAX_DIM || n > MAX_FRAMES {
            return None;
        }
        let duration_s = f64::from_le_bytes(head.get(16..24)?.try_into().ok()?);
        let body = bytes.get(HEADER..)?;
        if body.len() != n * 4 + n * dim * 2 {
            return None;
        }
        let (t, v) = body.split_at(n * 4);
        let times: Vec<f64> = t.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_le_bytes(*c))).collect();
        let vectors: Vec<f32> = v.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect();
        let e = Embeddings { dim, times, vectors, duration_s };
        (e.sound() && e.times.windows(2).all(|w| w[1] > w[0])).then_some(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Embeddings {
        Embeddings { dim: 4, times: vec![0.5, 1.5, 2.5], vectors: (0..12).map(|i| i as f32 / 7.0 - 0.5).collect(), duration_s: 3.0 }
    }

    #[test]
    fn a_round_trip_keeps_the_vectors_close_and_the_times() {
        let e = sample();
        let d = Embeddings::decode(&e.encode().unwrap()).unwrap();
        assert_eq!((d.dim, &d.times, d.duration_s), (e.dim, &e.times, e.duration_s));
        assert!(d.vectors.iter().zip(&e.vectors).all(|(a, b)| (a - b).abs() < 1e-2));
    }

    #[test]
    fn damaged_or_hostile_bytes_are_refused() {
        let good = sample().encode().unwrap();
        for cut in [0, 3, HEADER - 1, good.len() - 1] {
            assert!(Embeddings::decode(&good[..cut]).is_none());
        }
        let mut huge = good.clone();
        huge[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Embeddings::decode(&huge).is_none());
        let mut wrong = good.clone();
        wrong[4] = 9;
        assert!(Embeddings::decode(&wrong).is_none());
        let mut nan = sample();
        nan.vectors[0] = f32::NAN;
        assert!(nan.encode().is_none());
    }
}
