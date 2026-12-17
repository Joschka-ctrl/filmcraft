//! SigLIP base (patch 16, 224 px) on the CPU through candle: image and text embeddings. Thin on
//! purpose; everything that can be tested without the weights is in [`super::tags`].

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::siglip;
use tokenizers::Tokenizer;

use super::download::{TOKENIZER, WEIGHTS};

/// Side of the square input picture.
pub const IMAGE_SIZE: usize = 224;
/// Length every text is padded to.
const TEXT_LEN: usize = 64;
/// Images embedded in one forward pass.
pub const BATCH: usize = 8;

pub struct Siglip {
    model: siglip::Model,
    tokenizer: Tokenizer,
    device: Device,
    pad_id: u32,
    pub scale: f32,
    pub bias: f32,
}

fn e<T: std::fmt::Display>(what: &'static str) -> impl FnOnce(T) -> String {
    move |x| format!("{what}: {x}")
}

impl Siglip {
    /// Load the model from the folder the downloader filled.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let device = pick_device();
        let weights = std::fs::read(dir.join(WEIGHTS)).map_err(e("reading the weights"))?;
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, &device).map_err(e("opening the weights"))?;
        let scale = vb.get(&[1], "logit_scale").and_then(|t| t.exp()?.to_vec1::<f32>()).map_err(e("logit scale"))?.first().copied().unwrap_or(1.0);
        let bias = vb.get(&[1], "logit_bias").and_then(|t| t.to_vec1::<f32>()).map_err(e("logit bias"))?.first().copied().unwrap_or(0.0);
        let model = siglip::Model::new(&siglip::Config::base_patch16_224(), vb).map_err(e("building the model"))?;
        let bytes = std::fs::read(dir.join(TOKENIZER)).map_err(e("reading the tokenizer"))?;
        let tokenizer = Tokenizer::from_bytes(bytes).map_err(e("the tokenizer"))?;
        let pad_id = tokenizer.token_to_id("</s>").unwrap_or(1);
        Ok(Self { model, tokenizer, device, pad_id, scale, bias })
    }

    /// Embeddings of pictures given as `IMAGE_SIZE * IMAGE_SIZE * 3` RGB bytes (rows top to bottom).
    pub fn embed_images(&self, pictures: &[&[u8]]) -> Result<Vec<Vec<f32>>, String> {
        let side = IMAGE_SIZE;
        let mut out = Vec::with_capacity(pictures.len());
        for chunk in pictures.chunks(BATCH) {
            let mut data: Vec<f32> = Vec::with_capacity(chunk.len() * 3 * side * side);
            for pic in chunk {
                if pic.len() != side * side * 3 {
                    return Err("a picture has the wrong size".into());
                }
                // channels first, [-1, 1]
                for c in 0..3 {
                    data.extend(pic.iter().skip(c).step_by(3).map(|&v| f32::from(v) / 127.5 - 1.0));
                }
            }
            let t = Tensor::from_vec(data, (chunk.len(), 3, side, side), &self.device).map_err(e("pictures"))?;
            let f = self.model.get_image_features(&t).map_err(e("image features"))?;
            out.extend(rows(&f)?);
        }
        Ok(out)
    }

    /// Embeddings of sentences (lowercased, padded to 64 tokens as the model was trained).
    pub fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let enc = self.tokenizer.encode(text.to_lowercase(), true).map_err(e("tokenizing"))?;
            let mut ids: Vec<u32> = enc.get_ids().iter().copied().take(TEXT_LEN).collect();
            ids.resize(TEXT_LEN, self.pad_id);
            let t = Tensor::new(ids.as_slice(), &self.device).and_then(|t| t.unsqueeze(0)).map_err(e("tokens"))?;
            let f = self.model.get_text_features(&t).map_err(e("text features"))?;
            out.extend(rows(&f)?);
        }
        Ok(out)
    }
}

/// The GPU when the `cuda` feature is on and a CUDA device answers, else the CPU. A missing driver library makes
/// the CUDA loader panic; that is caught, so the CPU takes over.
fn pick_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(Ok(d)) = std::panic::catch_unwind(|| Device::new_cuda(0)) {
            return d;
        }
    }
    Device::Cpu
}

impl Siglip {
    /// Whether the model runs on the GPU.
    pub fn on_gpu(&self) -> bool {
        self.device.is_cuda()
    }
}

fn rows(t: &Tensor) -> Result<Vec<Vec<f32>>, String> {
    let n = t.dims2().map_err(e("shape"))?.0;
    (0..n).map(|i| t.i(i).and_then(|r| r.to_vec1::<f32>()).map_err(e("reading features"))).collect()
}

/// Squash a decoded picture (`rgba`, `w * h * 4`) to `IMAGE_SIZE` squared RGB with a box filter (the
/// whole picture is kept, as the model was trained on squashed pictures).
pub fn to_input(rgba: &[u8], w: usize, h: usize) -> Option<Vec<u8>> {
    if w == 0 || h == 0 || rgba.len() < w.checked_mul(h)?.checked_mul(4)? {
        return None;
    }
    let side = IMAGE_SIZE;
    let mut out = vec![0u8; side * side * 3];
    for y in 0..side {
        let (y0, y1) = (y * h / side, ((y + 1) * h).div_ceil(side).min(h).max(y * h / side + 1));
        for x in 0..side {
            let (x0, x1) = (x * w / side, ((x + 1) * w).div_ceil(side).min(w).max(x * w / side + 1));
            let mut sum = [0u32; 3];
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let o = (yy * w + xx) * 4;
                    for (c, s) in sum.iter_mut().enumerate() {
                        *s += u32::from(rgba.get(o + c).copied().unwrap_or(0));
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            for (c, s) in sum.iter().enumerate() {
                if let Some(px) = out.get_mut((y * side + x) * 3 + c) {
                    *px = (s / n.max(1)) as u8;
                }
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {

    /// Benchmark, not a check: how fast pictures are embedded on the device this build picks. Run with
    /// `FILMCRAFT_SIGLIP_DIR=<model folder> cargo test -p filmcraft-cut-to-music [--features cuda] perf_siglip -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn perf_siglip_embeds_pictures() {
        let Some(dir) = std::env::var_os("FILMCRAFT_SIGLIP_DIR") else { return };
        let m = Siglip::load(std::path::Path::new(&dir)).unwrap();
        let pics: Vec<Vec<u8>> = (0..64u32).map(|k| (0..IMAGE_SIZE * IMAGE_SIZE * 3).map(|i| ((i as u32 * 31 + k * 17) % 251) as u8).collect()).collect();
        let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
        let _ = m.embed_images(&refs[..8]).unwrap();
        let t = std::time::Instant::now();
        let out = m.embed_images(&refs).unwrap();
        let s = t.elapsed().as_secs_f64();
        eprintln!("SIGLIP on_gpu={} {} pictures in {:.2}s = {:.1} pictures/s", m.on_gpu(), out.len(), s, out.len() as f64 / s);
    }
    use super::*;

    #[test]
    fn a_picture_is_squashed_to_the_input_and_keeps_its_colours() {
        let (w, h) = (320, 180);
        let rgba: Vec<u8> = (0..w * h).flat_map(|i| if (i % w) < w / 2 { [200, 20, 20, 255] } else { [20, 20, 200, 255] }).collect();
        let r = to_input(&rgba, w, h).unwrap();
        assert_eq!(r.len(), IMAGE_SIZE * IMAGE_SIZE * 3);
        let at = |x: usize| (r[(100 * IMAGE_SIZE + x) * 3], r[(100 * IMAGE_SIZE + x) * 3 + 2]);
        assert!(at(10).0 > at(10).1 && at(210).1 > at(210).0);
        assert!(to_input(&rgba[..10], w, h).is_none() && to_input(&rgba, 0, h).is_none());
    }

    /// With the weights in `FILMCRAFT_SIGLIP_DIR`: a picture of red pixels is closer to "red" than to "a forest".
    #[test]
    fn the_real_model_tells_two_prompts_apart() {
        let Some(dir) = std::env::var_os("FILMCRAFT_SIGLIP_DIR") else { return };
        let Ok(m) = Siglip::load(Path::new(&dir)) else { return };
        let red = vec![[220u8, 20, 20]; IMAGE_SIZE * IMAGE_SIZE].concat();
        let img = m.embed_images(&[&red]).unwrap();
        let txt = m.embed_texts(&["a solid red picture".into(), "a photo of a dog".into()]).unwrap();
        let p = |t: &Vec<f32>| crate::vision::tags::probability(&img[0], t, m.scale, m.bias);
        assert!(p(&txt[0]) > p(&txt[1]));
    }
}
