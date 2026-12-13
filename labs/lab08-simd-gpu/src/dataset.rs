/// Array-of-Structures layout (Tier 1 baseline). Includes 12 bytes of cold metadata
/// columns (like a realistic wide database tuple) to demonstrate AoS cache-line waste
/// versus SoA columnar layout.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AosRow {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub cold_pad: [i32; 5], // 32 bytes/row total -> only 2 rows per 64-byte cache line
}

#[derive(Debug, Clone, Copy)]
pub struct QueryParams {
    pub threshold: i32,
    pub cap: i32,
}

/// Structure-of-Arrays columnar dataset (Tier 2 & Tier 3).
pub struct Dataset {
    pub x: Vec<i32>,
    pub y: Vec<i32>,
    pub z: Vec<i32>,
}

impl Dataset {
    /// Deterministic xorshift32 generator producing values across negative and positive ranges.
    pub fn generate(len: usize, seed: u32) -> Self {
        let mut x = Vec::with_capacity(len);
        let mut y = Vec::with_capacity(len);
        let mut z = Vec::with_capacity(len);
        let mut s = seed.max(1);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let xv = ((s & 0xFFFF) as i32) - 32_768; // [-32768, 32767]
            let yv = (((s >> 16) & 0xFFFF) as i32) - 32_768;
            let zv = ((s.wrapping_mul(2654435761) >> 20) as i32) - 2048; // [-2048, 2047]
            x.push(xv);
            y.push(yv);
            z.push(zv);
        }
        Self { x, y, z }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Logical volume of the 3 active 32-bit columns read (`3 * N * 4` bytes).
    pub fn active_bytes(&self) -> usize {
        self.len() * 3 * std::mem::size_of::<i32>()
    }

    pub fn to_aos(&self) -> Vec<AosRow> {
        let n = self.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(AosRow {
                x: self.x[i],
                y: self.y[i],
                z: self.z[i],
                cold_pad: [i as i32; 5],
            });
        }
        out
    }
}
