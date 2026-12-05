// ternz - lossless streaming archiver for ternary GGUF and safetensors checkpoints (TERNZ4).
// Single-file Rust std-only encoder/decoder:
//   rustc -D warnings -O ternz.rs -o ternz
//   ternz pack   [--sign] <in.gguf|in.safetensors> <out.tz>
//   ternz unpack <in.tz|->                         <out.gguf|out.safetensors|->

use std::convert::{TryFrom, TryInto};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

const MAGIC: &[u8; 8] = b"TERNZ4\0\0";
const FLAG_GGUF: u64 = 0;
const FLAG_SAFETENSORS: u64 = 1;
const CHUNK: usize = 1 << 21;
const LANES: usize = 4;
const RANS_L: u64 = 1 << 31;
const SCALE: u32 = 4096;
const SCALE_BITS: u32 = 12;
const SCALE_MASK: u64 = (SCALE as u64) - 1;
const ROW_LABELS: usize = 16;
const COL_CLASSES: usize = 16;
const F16_CTXS: usize = ROW_LABELS * COL_CLASSES;
const F16_BAND_ROWS: usize = 4096;
const TERN_BAND_ROWS: usize = 8192;
const GENERIC_BAND_BYTES: usize = 16 << 20;
const HDR_STRIPE_BYTES: usize = 1 << 18;
const HASH_BLK_BYTES: usize = 1 << 20;
const KMAX: usize = 8;
const SIGN_CTX: usize = 95;
const POW3: [u8; 5] = [1, 3, 9, 27, 81];

// round(4096 / (1 + exp(-(idx - 128) * 0.125))).clamp(1, 4094).
const SIGMOID_P12: [u16; 256] = [
       1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,
       1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,
       1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,
       1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    1,
       1,    2,    2,    2,    2,    3,    3,    3,    4,    4,    5,    5,    6,    7,    8,    9,
      10,   11,   13,   15,   17,   19,   21,   24,   27,   31,   35,   40,   45,   51,   58,   65,
      74,   83,   94,  106,  120,  136,  153,  172,  194,  219,  246,  277,  311,  349,  391,  437,
     488,  545,  606,  674,  747,  827,  912, 1004, 1102, 1205, 1314, 1428, 1546, 1668, 1793, 1920,
    2048, 2176, 2303, 2428, 2550, 2668, 2782, 2891, 2994, 3092, 3184, 3269, 3349, 3422, 3490, 3551,
    3608, 3659, 3705, 3747, 3785, 3819, 3850, 3877, 3902, 3924, 3943, 3960, 3976, 3990, 4002, 4013,
    4022, 4031, 4038, 4045, 4051, 4056, 4061, 4065, 4069, 4072, 4075, 4077, 4079, 4081, 4083, 4085,
    4086, 4087, 4088, 4089, 4090, 4091, 4091, 4092, 4092, 4093, 4093, 4093, 4094, 4094, 4094, 4094,
    4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094,
    4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094,
    4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094,
    4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094, 4094,
];

#[derive(Clone, Copy)]
struct TernP { pz: u16, pn: u16, pp: u16, pzn: u16 }

fn tern_pad() -> &'static [TernP; 512] {
    static PAD: OnceLock<[TernP; 512]> = OnceLock::new();
    PAD.get_or_init(|| {
        let mut t = [TernP { pz: 1, pn: 2047, pp: 2048, pzn: 2048 }; 512];
        for i in 0..512 {
            let clamped = (i as i32 - 128).clamp(0, 255) as usize;
            let pz = SIGMOID_P12[clamped];
            let rem = 4096 - pz;
            let pn = rem >> 1;
            t[i] = TernP { pz, pn, pp: rem - pn, pzn: pz + pn };
        }
        t
    })
}

// Granlund-Montgomery exact u64 division reciprocals for f in 2..=4096.
struct EncRcp {
    m: [u64; 4097],
    sh: [u8; 4097],
}

fn enc_rcp() -> &'static EncRcp {
    static RCP: OnceLock<Box<EncRcp>> = OnceLock::new();
    RCP.get_or_init(|| {
        let mut tab = Box::new(EncRcp { m: [0u64; 4097], sh: [0u8; 4097] });
        for f in 2u128..=4096u128 {
            let l = 32 - ((f - 1) as u32).leading_zeros();
            let m = (((1u128 << (64 + l)) + f - 1) / f - (1u128 << 64)) as u64;
            tab.m[f as usize] = m;
            tab.sh[f as usize] = (l - 1) as u8;
        }
        tab
    })
}

// Padded 512-entry fixed-point (2^16 scale) -log2(p) tables for zero-clamp mode pricing.
struct ZeroLogPad {
    z: [u32; 512],
    nz: [u32; 512],
}

fn zero_log_pad() -> &'static ZeroLogPad {
    static PAD: OnceLock<ZeroLogPad> = OnceLock::new();
    PAD.get_or_init(|| {
        let mut z = [0u32; 512];
        let mut nz = [0u32; 512];
        for i in 0..512 {
            let clamped = (i as i32 - 128).clamp(0, 255) as usize;
            let p = (SIGMOID_P12[clamped] as f64) / (SCALE as f64);
            z[i] = ((-p.log2()) * 65536.0).round() as u32;
            nz[i] = ((-(1.0 - p).log2()) * 65536.0).round() as u32;
        }
        ZeroLogPad { z, nz }
    })
}

struct Enc12 {
    buf: Vec<u32>,
    words: Vec<u32>,
    out: Vec<u8>,
}

impl Enc12 {
    fn new() -> Self { Enc12 { buf: Vec::new(), words: Vec::new(), out: Vec::new() } }
    fn with_capacity(est_events: usize) -> Self {
        let cap = est_events.min(CHUNK);
        Enc12 {
            buf: Vec::with_capacity(cap),
            words: Vec::with_capacity(cap / 8),
            out: Vec::with_capacity(est_events / 4 + 64),
        }
    }
    #[inline(always)]
    fn put(&mut self, cum: u16, freq: u16) {
        debug_assert!(freq >= 1 && (cum as u32) + (freq as u32) <= SCALE);
        self.buf.push(((cum as u32) << 13) | (freq as u32));
        if self.buf.len() == CHUNK { self.flush(); }
    }
    #[inline(always)]
    fn put_bin(&mut self, bit: bool, p1: u16) {
        if bit { self.put(0, p1); } else { self.put(p1, (SCALE as u16) - p1); }
    }
    #[inline(always)]
    fn put_tern_p(&mut self, sym: u8, tp: TernP) {
        let (cum, freq) = match sym {
            1 => (0u16, tp.pz),
            0 => (tp.pz, tp.pn),
            2 => (tp.pzn, tp.pp),
            _ => unreachable!(),
        };
        self.put(cum, freq);
    }
    fn flush(&mut self) {
        if self.buf.is_empty() { return; }
        let rcp = enc_rcp();
        let mut x = [RANS_L; LANES];
        self.words.clear();
        for (idx, &e) in self.buf.iter().enumerate().rev() {
            let lane = idx & 3;
            let f = (e & 0x1fff) as u64;
            let c = (e >> 13) as u64;
            let mut xl = x[lane];
            if xl >= ((RANS_L >> SCALE_BITS) << 32) * f {
                self.words.push(xl as u32);
                xl >>= 32;
            }
            let q = if f == 1 {
                xl
            } else {
                let m = unsafe { *rcp.m.get_unchecked(f as usize) };
                let sh = unsafe { *rcp.sh.get_unchecked(f as usize) };
                let t = ((xl as u128 * m as u128) >> 64) as u64;
                (t + ((xl - t) >> 1)) >> sh
            };
            let rem = xl - q * f;
            x[lane] = (q << SCALE_BITS) + rem + c;
        }
        self.out.reserve(LANES * 8 + self.words.len() * 4);
        for &xl in &x { self.out.extend_from_slice(&xl.to_le_bytes()); }
        for &w in self.words.iter().rev() { self.out.extend_from_slice(&w.to_le_bytes()); }
        self.buf.clear();
    }
    fn finish(mut self) -> Vec<u8> { self.flush(); self.out }
    fn take_out(&mut self) -> Vec<u8> {
        self.flush();
        std::mem::take(&mut self.out)
    }
}

struct Dec12<'a> {
    x: [u64; LANES],
    buf: &'a [u8],
    pos: usize,
    left: usize,
    lane: usize,
}

impl<'a> Dec12<'a> {
    fn new(buf: &'a [u8]) -> Self { Dec12 { x: [RANS_L; LANES], buf, pos: 0, left: 0, lane: 0 } }
    #[inline(always)]
    fn take4(&mut self) -> u64 {
        assert!(self.buf.len() - self.pos >= 4, "truncated rANS stream");
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap()) as u64;
        self.pos += 4;
        v
    }
    #[inline(always)]
    fn take8(&mut self) -> u64 {
        assert!(self.buf.len() - self.pos >= 8, "truncated rANS stream");
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        v
    }
    #[inline(never)]
    fn reload_chunk(&mut self) {
        assert!(self.x == [RANS_L; LANES], "corrupt rANS chunk boundary");
        for l in 0..LANES {
            let st = self.take8();
            assert!(st >= RANS_L && st < (RANS_L << 32), "corrupt rANS chunk state");
            self.x[l] = st;
        }
        self.left = CHUNK;
        self.lane = 0;
    }
    fn finish(&self) {
        assert!(self.x == [RANS_L; LANES] && self.pos == self.buf.len(), "corrupt rANS stream tail");
    }

    #[inline(always)]
    fn refill4(&mut self, mut n: [u64; 4]) {
        let mut p = self.pos;
        let bp = self.buf.as_ptr();
        unsafe {
            for ni in &mut n {
                if *ni < RANS_L {
                    *ni = (*ni << 32) | u32::from_le_bytes(*(bp.add(p) as *const [u8; 4])) as u64;
                    p += 4;
                }
            }
        }
        self.pos = p;
        self.x = n;
    }

    #[inline(always)]
    fn dec_lut(&mut self, lut: &[u32; SCALE as usize]) -> u8 {
        if self.left == 0 { self.reload_chunk(); }
        let l = self.lane;
        self.lane = (l + 1) & 3;
        self.left -= 1;
        let xl = self.x[l];
        let ent = lut[(xl & SCALE_MASK) as usize];
        let sym = (ent >> 24) as u8;
        let bias = ((ent >> 12) & 0xfff) as u64;
        let freq = ((ent & 0xfff) + 1) as u64;
        let mut xn = freq * (xl >> SCALE_BITS) + bias;
        if xn < RANS_L { xn = (xn << 32) | self.take4(); }
        self.x[l] = xn;
        sym
    }

    #[inline(always)]
    fn dec4_lut(&mut self, luts: [&[u32; SCALE as usize]; 4]) -> [u8; 4] {
        if self.left < 4 || self.lane != 0 || self.buf.len() - self.pos < 16 {
            return [
                self.dec_lut(luts[0]), self.dec_lut(luts[1]),
                self.dec_lut(luts[2]), self.dec_lut(luts[3]),
            ];
        }
        self.left -= 4;
        let [x0, x1, x2, x3] = self.x;
        let e = [
            luts[0][(x0 & SCALE_MASK) as usize], luts[1][(x1 & SCALE_MASK) as usize],
            luts[2][(x2 & SCALE_MASK) as usize], luts[3][(x3 & SCALE_MASK) as usize],
        ];
        self.refill4([
            (((e[0] & 0xfff) + 1) as u64) * (x0 >> SCALE_BITS) + (((e[0] >> 12) & 0xfff) as u64),
            (((e[1] & 0xfff) + 1) as u64) * (x1 >> SCALE_BITS) + (((e[1] >> 12) & 0xfff) as u64),
            (((e[2] & 0xfff) + 1) as u64) * (x2 >> SCALE_BITS) + (((e[2] >> 12) & 0xfff) as u64),
            (((e[3] & 0xfff) + 1) as u64) * (x3 >> SCALE_BITS) + (((e[3] >> 12) & 0xfff) as u64),
        ]);
        [(e[0] >> 24) as u8, (e[1] >> 24) as u8, (e[2] >> 24) as u8, (e[3] >> 24) as u8]
    }

    #[inline(always)]
    fn dec4_flat(&mut self, flat_luts: &[u32], o0: usize, o1: usize, o2: usize, o3: usize) -> [u8; 4] {
        if self.left < 4 || self.lane != 0 || self.buf.len() - self.pos < 16 {
            let l0: &[u32; 4096] = flat_luts[o0..o0 + 4096].try_into().unwrap();
            let l1: &[u32; 4096] = flat_luts[o1..o1 + 4096].try_into().unwrap();
            let l2: &[u32; 4096] = flat_luts[o2..o2 + 4096].try_into().unwrap();
            let l3: &[u32; 4096] = flat_luts[o3..o3 + 4096].try_into().unwrap();
            return [self.dec_lut(l0), self.dec_lut(l1), self.dec_lut(l2), self.dec_lut(l3)];
        }
        self.left -= 4;
        let [x0, x1, x2, x3] = self.x;
        let e = unsafe {
            [
                *flat_luts.get_unchecked(o0 + (x0 & SCALE_MASK) as usize),
                *flat_luts.get_unchecked(o1 + (x1 & SCALE_MASK) as usize),
                *flat_luts.get_unchecked(o2 + (x2 & SCALE_MASK) as usize),
                *flat_luts.get_unchecked(o3 + (x3 & SCALE_MASK) as usize),
            ]
        };
        self.refill4([
            (((e[0] & 0xfff) + 1) as u64) * (x0 >> SCALE_BITS) + (((e[0] >> 12) & 0xfff) as u64),
            (((e[1] & 0xfff) + 1) as u64) * (x1 >> SCALE_BITS) + (((e[1] >> 12) & 0xfff) as u64),
            (((e[2] & 0xfff) + 1) as u64) * (x2 >> SCALE_BITS) + (((e[2] >> 12) & 0xfff) as u64),
            (((e[3] & 0xfff) + 1) as u64) * (x3 >> SCALE_BITS) + (((e[3] >> 12) & 0xfff) as u64),
        ]);
        [(e[0] >> 24) as u8, (e[1] >> 24) as u8, (e[2] >> 24) as u8, (e[3] >> 24) as u8]
    }

    #[inline(always)]
    fn dec_bin(&mut self, p1: u16) -> bool {
        if self.left == 0 { self.reload_chunk(); }
        let l = self.lane;
        self.lane = (l + 1) & 3;
        self.left -= 1;
        let xl = self.x[l];
        let s = xl & SCALE_MASK;
        let p = p1 as u64;
        let bit = s < p;
        let (f, c) = if bit { (p, 0) } else { (SCALE as u64 - p, p) };
        let mut xn = f * (xl >> SCALE_BITS) + s - c;
        if xn < RANS_L { xn = (xn << 32) | self.take4(); }
        self.x[l] = xn;
        bit
    }

    #[inline(always)]
    fn dec4_bin(&mut self, p1: [u16; 4]) -> [bool; 4] {
        if self.left < 4 || self.lane != 0 || self.buf.len() - self.pos < 16 {
            return [
                self.dec_bin(p1[0]), self.dec_bin(p1[1]),
                self.dec_bin(p1[2]), self.dec_bin(p1[3]),
            ];
        }
        self.left -= 4;
        let x = self.x;
        let mut out = [false; 4];
        let mut n = [0u64; 4];
        for l in 0..4 {
            let s = x[l] & SCALE_MASK;
            let p = p1[l] as u64;
            let b = s < p;
            let (f, c) = if b { (p, 0) } else { (4096 - p, p) };
            out[l] = b;
            n[l] = f * (x[l] >> SCALE_BITS) + s - c;
        }
        self.refill4(n);
        out
    }

    #[inline(always)]
    fn dec_tern(&mut self, p_zero: u16) -> u8 {
        if self.left == 0 { self.reload_chunk(); }
        let l = self.lane;
        self.lane = (l + 1) & 3;
        self.left -= 1;
        let xl = self.x[l];
        let s = xl & SCALE_MASK;
        let pz = p_zero as u64;
        let rem = 4096 - pz;
        let pn = rem >> 1;
        let (sym, f, c) = if s < pz {
            (1u8, pz, 0u64)
        } else if s < pz + pn {
            (0u8, pn, pz)
        } else {
            (2u8, rem - pn, pz + pn)
        };
        let mut xn = f * (xl >> SCALE_BITS) + s - c;
        if xn < RANS_L { xn = (xn << 32) | self.take4(); }
        self.x[l] = xn;
        sym
    }

    #[inline(always)]
    fn dec4_tern_packed(&mut self, tp: [TernP; 4]) -> u8 {
        if self.left < 4 || self.lane != 0 || self.buf.len() - self.pos < 16 {
            return self.dec_tern(tp[0].pz)
                | (self.dec_tern(tp[1].pz) << 2)
                | (self.dec_tern(tp[2].pz) << 4)
                | (self.dec_tern(tp[3].pz) << 6);
        }
        self.left -= 4;
        let x = self.x;
        let mut acc = 0u8;
        let mut n = [0u64; 4];
        for l in 0..4 {
            let s = x[l] & SCALE_MASK;
            let pz = tp[l].pz as u64;
            let pzn = tp[l].pzn as u64;
            let is_z = s < pz;
            let is_n = s < pzn;
            let y = if is_z { 1u8 } else if is_n { 0u8 } else { 2u8 };
            let f = if is_z { pz } else if is_n { tp[l].pn as u64 } else { tp[l].pp as u64 };
            let c = if is_z { 0 } else if is_n { pz } else { pzn };
            acc |= y << (2 * l);
            n[l] = f * (x[l] >> SCALE_BITS) + s - c;
        }
        self.refill4(n);
        acc
    }
}

// ============================================================================
// 2. Flat 256-Symbol 12-Bit Frequency Tables & Packed L1 Decode LUTs
// ============================================================================

struct EncTab256 {
    freq: [u16; 256],
    cum: [u16; 256],
}

impl EncTab256 {
    fn from_counts(counts: &[u64; 256]) -> Self {
        let freq = normalize_counts_4096(counts);
        let mut cum = [0u16; 256];
        let mut acc = 0u16;
        for i in 0..256 { cum[i] = acc; acc += freq[i]; }
        debug_assert_eq!(acc, SCALE as u16);
        EncTab256 { freq, cum }
    }
}

fn normalize_counts_4096(counts: &[u64; 256]) -> [u16; 256] {
    let mut freq = [0u16; 256];
    let tot: u64 = counts.iter().sum();
    if tot == 0 {
        freq[0] = SCALE as u16;
        return freq;
    }
    let mut active: Vec<usize> = Vec::new();
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 { active.push(s); }
    }
    if active.len() == 1 {
        freq[active[0]] = SCALE as u16;
        return freq;
    }
    let mut sum = 0u32;
    for &s in &active {
        let f = (((counts[s] as u128) * (SCALE as u128)) / (tot as u128)) as u32;
        let f = f.max(1);
        freq[s] = f as u16;
        sum += f;
    }
    if sum < SCALE {
        let mut rem = SCALE - sum;
        // Give extra weight to symbols with largest fractional loss (or highest count)
        let mut order = active.clone();
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
        let mut k = 0usize;
        while rem > 0 {
            freq[order[k % order.len()]] += 1;
            rem -= 1;
            k += 1;
        }
    } else if sum > SCALE {
        let mut extra = sum - SCALE;
        let mut order = active.clone();
        order.sort_by(|&a, &b| freq[b].cmp(&freq[a]).then(a.cmp(&b)));
        while extra > 0 {
            let mut progressed = false;
            for &s in &order {
                if extra == 0 { break; }
                if freq[s] > 1 {
                    freq[s] -= 1;
                    extra -= 1;
                    progressed = true;
                }
            }
            assert!(progressed, "cannot normalize 256-symbol histogram to 4096");
        }
    }
    freq
}

fn write_freq256(out: &mut Vec<u8>, freq: &[u16; 256]) {
    let active: Vec<usize> = (0..256).filter(|&s| freq[s] > 0).collect();
    assert!(!active.is_empty());
    if active.len() == 1 {
        out.push(0u8);
        out.push(active[0] as u8);
    } else if active.len() <= 128 {
        out.push(1u8);
        out.push(active.len() as u8);
        for &s in &active {
            out.push(s as u8);
            out.extend_from_slice(&freq[s].to_le_bytes());
        }
    } else {
        out.push(2u8);
        for &f in freq { out.extend_from_slice(&f.to_le_bytes()); }
    }
}

fn read_freq256(buf: &[u8], pos: &mut usize) -> [u16; 256] {
    assert!(*pos < buf.len(), "truncated freq256 mode");
    let mode = buf[*pos];
    *pos += 1;
    let mut freq = [0u16; 256];
    match mode {
        0 => {
            assert!(*pos < buf.len(), "truncated freq256 single symbol");
            let sym = buf[*pos] as usize;
            *pos += 1;
            freq[sym] = SCALE as u16;
        }
        1 => {
            assert!(*pos < buf.len(), "truncated freq256 sparse count");
            let k = buf[*pos] as usize;
            *pos += 1;
            assert!((2..=128).contains(&k), "non-canonical freq256 sparse count");
            assert!(buf.len() - *pos >= k * 3, "truncated freq256 sparse entries");
            let mut prev = -1i32;
            let mut sum = 0u32;
            for _ in 0..k {
                let s = buf[*pos] as usize;
                let f = u16::from_le_bytes([buf[*pos + 1], buf[*pos + 2]]);
                *pos += 3;
                assert!((s as i32) > prev && f >= 1 && (f as u32) < SCALE, "corrupt freq256 sparse entry");
                prev = s as i32;
                freq[s] = f;
                sum += f as u32;
            }
            assert!(sum == SCALE, "corrupt freq256 sparse sum");
        }
        2 => {
            assert!(buf.len() - *pos >= 512, "truncated freq256 dense table");
            let mut sum = 0u32;
            let mut active = 0usize;
            for s in 0..256 {
                let f = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]);
                *pos += 2;
                freq[s] = f;
                sum += f as u32;
                if f > 0 { active += 1; }
            }
            assert!(sum == SCALE && active > 128, "corrupt or non-canonical freq256 dense table");
        }
        _ => panic!("corrupt freq256 mode"),
    }
    freq
}

// Pack each slot in [0, 4096) as: sym[31:24] | bias[23:12] | (freq - 1)[11:0].
fn build_lut256(freq: &[u16; 256]) -> Box<[u32; SCALE as usize]> {
    let mut lut = Box::new([0u32; SCALE as usize]);
    let mut cum = 0usize;
    for s in 0..256 {
        let f = freq[s] as usize;
        if f == 0 { continue; }
        let top = ((s as u32) << 24) | ((f as u32) - 1);
        for bias in 0..f {
            lut[cum + bias] = top | ((bias as u32) << 12);
        }
        cum += f;
    }
    assert!(cum == SCALE as usize, "invalid LUT sum");
    lut
}

// Generic plane codec: mode 0 = raw, mode 1 = FlatLut256 + 4-lane rANS.
fn encode_plane(data: &[u8]) -> Vec<u8> {
    if data.is_empty() { return vec![0u8]; }
    let mut counts = [0u64; 256];
    for &b in data { counts[b as usize] += 1; }
    let tab = EncTab256::from_counts(&counts);
    let mut e = Enc12::new();
    for &b in data { e.put(tab.cum[b as usize], tab.freq[b as usize]); }
    let r = e.finish();
    let mut cand = Vec::with_capacity(1 + 513 + r.len());
    cand.push(1u8);
    write_freq256(&mut cand, &tab.freq);
    cand.extend_from_slice(&r);
    if cand.len() >= 1 + data.len() {
        let mut raw = Vec::with_capacity(1 + data.len());
        raw.push(0u8);
        raw.extend_from_slice(data);
        raw
    } else {
        cand
    }
}

fn decode_plane(comp: &[u8], dst: &mut [u8]) {
    assert!(!comp.is_empty(), "empty plane stream");
    let mode = comp[0];
    match mode {
        0 => {
            assert!(comp.len() == 1 + dst.len(), "corrupt raw plane length");
            dst.copy_from_slice(&comp[1..]);
        }
        1 => {
            assert!(!dst.is_empty(), "non-canonical rANS mode on empty plane");
            let mut p = 1usize;
            let freq = read_freq256(comp, &mut p);
            let lut = build_lut256(&freq);
            let mut d = Dec12::new(&comp[p..]);
            let mut chunks = dst.chunks_exact_mut(4);
            for ch in &mut chunks {
                let v = d.dec4_lut([&lut, &lut, &lut, &lut]);
                ch.copy_from_slice(&v);
            }
            for b in chunks.into_remainder() {
                *b = d.dec_lut(&lut);
            }
            d.finish();
        }
        _ => panic!("corrupt plane mode"),
    }
}

// ============================================================================
// 3. Streaming 1 MiB Block-Tree 64-Bit Hash (Bit-Identical to Parallel Hash)
// ============================================================================

fn block_hash64(s: &[u8], bi: u64) -> u64 {
    let seed = (bi.wrapping_add(1)).wrapping_mul(0x9e3779b97f4a7c15);
    let mut a0 = seed ^ 0x243f6a8885a308d3;
    let mut a1 = seed ^ 0x13198a2e03707344;
    let mut a2 = seed ^ 0xa4093822299f31d0;
    let mut a3 = seed ^ 0x082efa98ec4e6c89;
    let n32 = s.len() >> 5;
    for i in 0..n32 {
        let p = i << 5;
        let w0 = u64::from_le_bytes(s[p..p + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(s[p + 8..p + 16].try_into().unwrap());
        let w2 = u64::from_le_bytes(s[p + 16..p + 24].try_into().unwrap());
        let w3 = u64::from_le_bytes(s[p + 24..p + 32].try_into().unwrap());
        a0 = (a0 ^ w0).wrapping_mul(0x9e3779b97f4a7c15); a0 ^= a0 >> 31;
        a1 = (a1 ^ w1).wrapping_mul(0xbf58476d1ce4e5b9); a1 ^= a1 >> 31;
        a2 = (a2 ^ w2).wrapping_mul(0x94d049bb133111eb); a2 ^= a2 >> 31;
        a3 = (a3 ^ w3).wrapping_mul(0xd6e8feb86659fd93); a3 ^= a3 >> 31;
    }
    let mut h = a0.wrapping_mul(0x9e3779b97f4a7c15)
        ^ a1.wrapping_mul(0xbf58476d1ce4e5b9)
        ^ a2.wrapping_mul(0x94d049bb133111eb)
        ^ a3.wrapping_mul(0xd6e8feb86659fd93);
    h ^= s.len() as u64;
    for &b in &s[n32 << 5..] {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        h ^= h >> 32;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^ (h >> 33)
}

struct StreamingHash64 {
    partial: Vec<u8>,
    bhashes: Vec<u64>,
    total_len: u64,
}

impl StreamingHash64 {
    fn new() -> Self {
        StreamingHash64 { partial: Vec::with_capacity(HASH_BLK_BYTES), bhashes: Vec::new(), total_len: 0 }
    }
    fn update(&mut self, mut data: &[u8], nthreads: usize) {
        self.total_len += data.len() as u64;
        if !self.partial.is_empty() {
            let need = HASH_BLK_BYTES - self.partial.len();
            let take = need.min(data.len());
            self.partial.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.partial.len() == HASH_BLK_BYTES {
                let bi = self.bhashes.len() as u64;
                self.bhashes.push(block_hash64(&self.partial, bi));
                self.partial.clear();
            }
        }
        let full_blks = data.len() / HASH_BLK_BYTES;
        if full_blks > 0 {
            let base_bi = self.bhashes.len();
            if full_blks <= 2 || nthreads <= 1 {
                for i in 0..full_blks {
                    let s0 = i * HASH_BLK_BYTES;
                    self.bhashes.push(block_hash64(&data[s0..s0 + HASH_BLK_BYTES], (base_bi + i) as u64));
                }
            } else {
                let mut tmp = vec![0u64; full_blks];
                let next = AtomicUsize::new(0);
                let tp = tmp.as_mut_ptr() as usize;
                std::thread::scope(|sc| for _ in 0..nthreads.min(full_blks) {
                    sc.spawn(|| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= full_blks { break; }
                        let s0 = i * HASH_BLK_BYTES;
                        let h = block_hash64(&data[s0..s0 + HASH_BLK_BYTES], (base_bi + i) as u64);
                        unsafe { *(tp as *mut u64).add(i) = h; }
                    });
                });
                self.bhashes.extend_from_slice(&tmp);
            }
            data = &data[full_blks * HASH_BLK_BYTES..];
        }
        if !data.is_empty() {
            self.partial.extend_from_slice(data);
        }
    }
    fn finish(mut self) -> u64 {
        if self.total_len == 0 { return 0xcbf29ce484222325u64; }
        if !self.partial.is_empty() {
            let bi = self.bhashes.len() as u64;
            self.bhashes.push(block_hash64(&self.partial, bi));
            self.partial.clear();
        }
        let mut total = self.total_len.wrapping_mul(0x9e3779b97f4a7c15);
        for bh in self.bhashes {
            total = (total ^ bh).wrapping_mul(0x100000001b3);
            total ^= total >> 29;
        }
        total
    }
}

fn hash_file_streaming(path: &str, nthreads: usize) -> (u64, u64) {
    let mut f = File::open(path).expect("open input for hash");
    let mut h = StreamingHash64::new();
    let mut buf = vec![0u8; 8 * HASH_BLK_BYTES];
    loop {
        let mut got = 0usize;
        while got < buf.len() {
            let n = f.read(&mut buf[got..]).expect("read input");
            if n == 0 { break; }
            got += n;
        }
        if got == 0 { break; }
        h.update(&buf[..got], nthreads);
        if got < buf.len() { break; }
    }
    let len = h.total_len;
    (len, h.finish())
}

// ============================================================================
// 4. Container Parsers: GGUF + Safetensors
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Container { Gguf, Safetensors }

#[derive(Clone)]
struct Tensor {
    name: String,
    dims: Vec<u64>,
    ty: u32, // GGUF type id, or synthetic id for safetensors (1=F16, 30=BF16, 0=F32, 1001=I8, 1002=U8, 9999=other)
    start: u64,
    size: u64,
    orig_idx: usize,
}

struct ContainerMeta {
    kind: Container,
    align: usize,
    header_end: u64,
    tensors: Vec<Tensor>,
}

struct Rd<'a> { b: &'a [u8], p: usize }
impl<'a> Rd<'a> {
    fn need(&self, n: usize) { assert!(self.b.len() - self.p >= n, "truncated GGUF header"); }
    fn u8(&mut self) -> u8 { self.need(1); let v = self.b[self.p]; self.p += 1; v }
    fn u16(&mut self) -> u16 { self.need(2); let v = u16::from_le_bytes(self.b[self.p..self.p + 2].try_into().unwrap()); self.p += 2; v }
    fn u32(&mut self) -> u32 { self.need(4); let v = u32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap()); self.p += 4; v }
    fn u64(&mut self) -> u64 { self.need(8); let v = u64::from_le_bytes(self.b[self.p..self.p + 8].try_into().unwrap()); self.p += 8; v }
    fn string(&mut self) -> String {
        let n = usize::try_from(self.u64()).expect("GGUF string length overflow");
        self.need(n);
        let s = String::from_utf8_lossy(&self.b[self.p..self.p + n]).into_owned();
        self.p += n;
        s
    }
    fn skip_value(&mut self, ty: u32, depth: u32) -> Option<u64> {
        assert!(depth <= 4, "GGUF array nesting > 4");
        match ty {
            0 => Some(self.u8() as u64),
            1 | 7 => { self.need(1); self.p += 1; None }
            2 => Some(self.u16() as u64),
            3 => { self.need(2); self.p += 2; None }
            4 => Some(self.u32() as u64),
            5 => { let v = self.u32() as i32; if v >= 0 { Some(v as u64) } else { None } }
            6 => { self.need(4); self.p += 4; None }
            8 => { self.string(); None }
            9 => {
                let et = self.u32();
                let n = self.u64();
                assert!(n <= (self.b.len() - self.p) as u64, "truncated GGUF array");
                for _ in 0..n { self.skip_value(et, depth + 1); }
                None
            }
            10 => Some(self.u64()),
            11 => { let v = self.u64() as i64; if v >= 0 { Some(v as u64) } else { None } }
            12 => { self.need(8); self.p += 8; None }
            _ => panic!("unknown GGUF value type {}", ty),
        }
    }
}

fn align_up_u64(x: u64, align: u64) -> Option<u64> {
    x.checked_add(align - 1).map(|v| (v / align) * align)
}

fn parse_gguf_header(b: &[u8], total: u64) -> ContainerMeta {
    assert!(b.len() >= 24 && &b[..4] == b"GGUF", "not a GGUF file");
    let mut r = Rd { b, p: 4 };
    let _version = r.u32();
    let (nt, nkv) = (r.u64(), r.u64());
    assert!(nt <= (b.len() / 16) as u64 && nkv <= (b.len() / 12) as u64, "corrupt GGUF header counts");
    let mut align = 32usize;
    for _ in 0..nkv {
        let key = r.string();
        let ty = r.u32();
        let v = r.skip_value(ty, 0);
        if key == "general.alignment" {
            let a = usize::try_from(v.expect("alignment must be non-negative")).expect("alignment overflow");
            assert!(a > 0 && a.is_power_of_two() && a <= (1 << 20), "invalid general.alignment");
            align = a;
        }
    }
    let mut ts = Vec::with_capacity(nt as usize);
    for orig_idx in 0..(nt as usize) {
        let name = r.string();
        let nd = r.u32();
        assert!(nd <= 16, "tensor nd > 16");
        let dims: Vec<u64> = (0..nd).map(|_| r.u64()).collect();
        let ty = r.u32();
        let off = r.u64();
        ts.push(Tensor { name, dims, ty, start: off, size: 0, orig_idx });
    }
    let data_start = align_up_u64(r.p as u64, align as u64).expect("alignment overflow");
    assert!(data_start <= total, "corrupt GGUF: data_start > total");
    let data_len = total - data_start;
    ts.sort_by_key(|t| (t.start, t.orig_idx));
    for i in 0..ts.len() {
        let end = if i + 1 < ts.len() { ts[i + 1].start } else { data_len };
        assert!(end >= ts[i].start && end <= data_len, "corrupt GGUF tensor offsets");
        ts[i].size = end - ts[i].start;
        ts[i].start = ts[i].start.checked_add(data_start).expect("tensor start overflow");
    }
    let header_end = ts.first().map(|t| t.start).unwrap_or(total);
    ContainerMeta { kind: Container::Gguf, align, header_end, tensors: ts }
}

// Minimal strict JSON parser for safetensors headers (std-only, zero dependencies).
struct Jp<'a> { b: &'a [u8], p: usize }
impl<'a> Jp<'a> {
    fn ws(&mut self) {
        while self.p < self.b.len() && matches!(self.b[self.p], b' ' | b'\t' | b'\r' | b'\n') {
            self.p += 1;
        }
    }
    fn expect(&mut self, ch: u8) {
        self.ws();
        assert!(self.p < self.b.len() && self.b[self.p] == ch, "invalid safetensors JSON");
        self.p += 1;
    }
    fn peek(&mut self) -> u8 {
        self.ws();
        assert!(self.p < self.b.len(), "truncated safetensors JSON");
        self.b[self.p]
    }
    fn string(&mut self) -> String {
        self.expect(b'"');
        let mut out = String::new();
        while self.p < self.b.len() {
            let c = self.b[self.p];
            self.p += 1;
            if c == b'"' { return out; }
            if c == b'\\' {
                assert!(self.p < self.b.len(), "truncated JSON escape");
                let e = self.b[self.p];
                self.p += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        assert!(self.b.len() - self.p >= 4, "truncated JSON unicode escape");
                        let hex = std::str::from_utf8(&self.b[self.p..self.p + 4]).expect("utf8");
                        let code = u32::from_str_radix(hex, 16).expect("hex");
                        self.p += 4;
                        assert!(code != 0 && !(0xD800..=0xDFFF).contains(&code), "invalid JSON unicode scalar");
                        out.push(if code < 0x80 { code as u8 as char } else { '?' });
                    }
                    _ => panic!("unknown JSON escape"),
                }
            } else {
                out.push(c as char);
            }
        }
        panic!("unterminated JSON string");
    }
    fn u64_val(&mut self) -> u64 {
        self.ws();
        let start = self.p;
        while self.p < self.b.len() && self.b[self.p].is_ascii_digit() { self.p += 1; }
        assert!(self.p > start, "expected JSON integer");
        std::str::from_utf8(&self.b[start..self.p]).unwrap().parse::<u64>().expect("u64 overflow")
    }
    fn skip_any(&mut self, depth: u32) {
        assert!(depth <= 8, "JSON nesting too deep");
        match self.peek() {
            b'"' => { self.string(); }
            b'{' => {
                self.p += 1;
                if self.peek() == b'}' { self.p += 1; return; }
                loop {
                    self.string();
                    self.expect(b':');
                    self.skip_any(depth + 1);
                    if self.peek() == b',' { self.p += 1; } else { break; }
                }
                self.expect(b'}');
            }
            b'[' => {
                self.p += 1;
                if self.peek() == b']' { self.p += 1; return; }
                loop {
                    self.skip_any(depth + 1);
                    if self.peek() == b',' { self.p += 1; } else { break; }
                }
                self.expect(b']');
            }
            _ => {
                while self.p < self.b.len() && !matches!(self.b[self.p], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                    self.p += 1;
                }
            }
        }
    }
}

fn parse_safetensors_header(b: &[u8], total: u64) -> ContainerMeta {
    assert!(b.len() >= 10, "not a safetensors file");
    let hlen = u64::from_le_bytes(b[..8].try_into().unwrap());
    let data_start = 8u64.checked_add(hlen).expect("safetensors header overflow");
    assert!(data_start <= total && (data_start as usize) <= b.len(), "corrupt safetensors header length");
    let json = &b[8..data_start as usize];
    let mut jp = Jp { b: json, p: 0 };
    jp.expect(b'{');
    let mut ts: Vec<Tensor> = Vec::new();
    let mut orig_idx = 0usize;
    if jp.peek() != b'}' {
        loop {
            let name = jp.string();
            jp.expect(b':');
            if name == "__metadata__" {
                jp.skip_any(0);
            } else {
                jp.expect(b'{');
                let mut dtype = String::new();
                let mut has_dtype = false;
                let mut shape: Vec<u64> = Vec::new();
                let mut has_shape = false;
                let mut offsets: Option<(u64, u64)> = None;
                if jp.peek() != b'}' {
                    loop {
                        let k = jp.string();
                        jp.expect(b':');
                        match k.as_str() {
                            "dtype" => { dtype = jp.string(); has_dtype = true; }
                            "shape" => {
                                jp.expect(b'[');
                                if jp.peek() != b']' {
                                    loop {
                                        assert!(shape.len() < 16, "safetensors shape nd > 16");
                                        shape.push(jp.u64_val());
                                        if jp.peek() == b',' { jp.p += 1; } else { break; }
                                    }
                                }
                                jp.expect(b']');
                                has_shape = true;
                            }
                            "data_offsets" => {
                                jp.expect(b'[');
                                let a = jp.u64_val();
                                jp.expect(b',');
                                let z = jp.u64_val();
                                jp.expect(b']');
                                offsets = Some((a, z));
                            }
                            _ => jp.skip_any(0),
                        }
                        if jp.peek() == b',' { jp.p += 1; } else { break; }
                    }
                }
                jp.expect(b'}');
                assert!(has_dtype && has_shape, "missing safetensors dtype or shape");
                let (s0, s1) = offsets.expect("missing safetensors data_offsets");
                assert!(s1 >= s0 && data_start.checked_add(s1).map_or(false, |e| e <= total), "invalid safetensors offsets");
                let ty = match dtype.as_str() {
                    "F16" => 1u32,
                    "BF16" => 30u32,
                    "F32" => 0u32,
                    "I8" => 1001u32,
                    "U8" => 1002u32,
                    _ => 9999u32,
                };
                // Safetensors shapes are row-major [rows, cols]; reverse so dims[0] == ne0 (inner stride) matching GGUF!
                shape.reverse();
                ts.push(Tensor { name, dims: shape, ty, start: data_start + s0, size: s1 - s0, orig_idx });
                orig_idx += 1;
            }
            if jp.peek() == b',' { jp.p += 1; } else { break; }
        }
    }
    jp.expect(b'}');
    jp.ws();
    assert!(jp.p == jp.b.len(), "trailing garbage in safetensors JSON");
    ts.sort_by_key(|t| (t.start, t.orig_idx));
    // Verify non-overlapping and insert explicit gap tensors if safetensors has padding/trailing bytes.
    let mut tiled: Vec<Tensor> = Vec::new();
    let mut cur = data_start;
    for t in ts {
        assert!(t.start >= cur, "overlapping safetensors ranges");
        if t.start > cur {
            tiled.push(Tensor { name: "__gap__".to_string(), dims: vec![t.start - cur], ty: 9999, start: cur, size: t.start - cur, orig_idx: usize::MAX });
        }
        cur = t.start + t.size;
        tiled.push(t);
    }
    if cur < total {
        tiled.push(Tensor { name: "__tail__".to_string(), dims: vec![total - cur], ty: 9999, start: cur, size: total - cur, orig_idx: usize::MAX });
    }
    ContainerMeta { kind: Container::Safetensors, align: 1, header_end: data_start, tensors: tiled }
}

fn read_container_header_from_file(path: &str, total: u64) -> (Vec<u8>, ContainerMeta) {
    let mut f = File::open(path).expect("open input");
    let mut probe = [0u8; 8];
    assert!(total >= 8, "input file too small");
    f.read_exact(&mut probe).expect("read magic");
    if &probe[..4] == b"GGUF" {
        let mut cap = (total.min(16 << 20)) as usize;
        loop {
            let mut buf = vec![0u8; cap];
            f.seek(SeekFrom::Start(0)).expect("seek");
            f.read_exact(&mut buf).expect("read GGUF header prefix");
            let parsed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| parse_gguf_header(&buf, total)));
            match parsed {
                Ok(meta) => {
                    let hend = usize::try_from(meta.header_end).expect("header_end overflow");
                    if hend <= buf.len() {
                        buf.truncate(hend);
                    } else {
                        buf.resize(hend, 0);
                        f.seek(SeekFrom::Start(0)).expect("seek");
                        f.read_exact(&mut buf).expect("read full GGUF header");
                    }
                    return (buf, meta);
                }
                Err(_) if (cap as u64) < total.min(1u64 << 28) => {
                    cap = ((cap as u64) * 4).min(total.min(1u64 << 28)) as usize;
                }
                Err(e) => std::panic::resume_unwind(e),
            }
        }
    } else {
        let hlen = u64::from_le_bytes(probe);
        let hend = 8u64.checked_add(hlen).expect("safetensors header overflow");
        assert!(hend <= total && hend <= (1u64 << 28), "invalid GGUF/safetensors header");
        let mut buf = vec![0u8; hend as usize];
        f.seek(SeekFrom::Start(0)).expect("seek");
        f.read_exact(&mut buf).expect("read safetensors header");
        let meta = parse_safetensors_header(&buf, total);
        (buf, meta)
    }
}

// ============================================================================
// 5. Ternary Unpack / Pack Formats
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tern { I2S, Q2G64, Q2G128, PQ2, TQ1, TQ2, PTQ1, I8Tern, U8Tern }

impl Tern {
    fn group_weights(self) -> usize {
        match self {
            Tern::I8Tern | Tern::U8Tern => 4,
            Tern::Q2G64 => 64,
            Tern::I2S | Tern::Q2G128 | Tern::PQ2 | Tern::PTQ1 => 128,
            Tern::TQ1 | Tern::TQ2 => 256,
        }
    }
    fn block_bytes(self) -> usize {
        match self {
            Tern::I8Tern | Tern::U8Tern => 4,
            Tern::I2S => 32,
            Tern::Q2G64 => 18,
            Tern::Q2G128 | Tern::PQ2 => 34,
            Tern::TQ1 => 54,
            Tern::TQ2 => 66,
            Tern::PTQ1 => 28,
        }
    }
    fn has_scales(self) -> bool {
        !matches!(self, Tern::I2S | Tern::I8Tern | Tern::U8Tern)
    }
}

#[inline]
fn encode_trit5(t: [u8; 5]) -> u8 {
    let v = ((((t[0] as u32 * 3 + t[1] as u32) * 3 + t[2] as u32) * 3 + t[3] as u32) * 3 + t[4] as u32) * 256 + 242;
    (v / 243) as u8
}
#[inline]
fn encode_trit4(t: [u8; 4]) -> u8 {
    let v = ((((t[0] as u32 * 3 + t[1] as u32) * 3 + t[2] as u32) * 3 + t[3] as u32) * 3) * 256 + 242;
    (v / 243) as u8
}

fn unpack_ternary(kind: Tern, ne0: usize, rows: usize, src: &[u8]) -> Option<(Vec<u16>, Vec<u8>)> {
    let n = rows * ne0;
    let gw = kind.group_weights();
    let bb = kind.block_bytes();
    let nblk = n / gw;
    let mut scales = if kind.has_scales() { vec![0u16; nblk] } else { Vec::new() };
    let mut wbuf = vec![0u8; n >> 2];
    let bad2 = |b: u8| (b & (b >> 1) & 0x55) != 0;

    match kind {
        Tern::I8Tern => {
            for b in 0..(n >> 2) {
                let mut acc = 0u8;
                for sub in 0..4 {
                    let v = src[b * 4 + sub] as i8;
                    let sym = match v { -1 => 0u8, 0 => 1u8, 1 => 2u8, _ => return None };
                    acc |= sym << (2 * sub);
                }
                wbuf[b] = acc;
            }
        }
        Tern::U8Tern => {
            for b in 0..(n >> 2) {
                let mut acc = 0u8;
                for sub in 0..4 {
                    let v = src[b * 4 + sub];
                    if v > 2 { return None; }
                    acc |= v << (2 * sub);
                }
                wbuf[b] = acc;
            }
        }
        Tern::I2S => {
            for b in 0..nblk {
                let blk = &src[b * 32..b * 32 + 32];
                let dst = &mut wbuf[b * 32..b * 32 + 32];
                for m in 0..32 { if bad2(blk[m]) { return None; } }
                for e in 0..128 {
                    let sym = (blk[e & 31] >> (6 - 2 * (e >> 5))) & 3;
                    dst[e >> 2] |= sym << (2 * (e & 3));
                }
            }
        }
        Tern::Q2G64 => {
            for b in 0..nblk {
                let blk = &src[b * 18..b * 18 + 18];
                scales[b] = u16::from_le_bytes([blk[0], blk[1]]);
                for &x in &blk[2..18] { if bad2(x) { return None; } }
                wbuf[b * 16..b * 16 + 16].copy_from_slice(&blk[2..18]);
            }
        }
        Tern::Q2G128 | Tern::PQ2 => {
            for b in 0..nblk {
                let blk = &src[b * 34..b * 34 + 34];
                scales[b] = u16::from_le_bytes([blk[0], blk[1]]);
                for &x in &blk[2..34] { if bad2(x) { return None; } }
                wbuf[b * 32..b * 32 + 32].copy_from_slice(&blk[2..34]);
            }
        }
        Tern::TQ2 => {
            for b in 0..nblk {
                let blk = &src[b * 66..b * 66 + 66];
                scales[b] = u16::from_le_bytes([blk[64], blk[65]]);
                let dst = &mut wbuf[b * 64..b * 64 + 64];
                for &x in &blk[..64] { if bad2(x) { return None; } }
                for half in 0..2 {
                    for l in 0..4 {
                        for m in 0..32 {
                            let sym = (blk[half * 32 + m] >> (2 * l)) & 3;
                            let e = half * 128 + l * 32 + m;
                            dst[e >> 2] |= sym << (2 * (e & 3));
                        }
                    }
                }
            }
        }
        Tern::TQ1 | Tern::PTQ1 => {
            let (c1, c2, nqh) = if kind == Tern::TQ1 { (32usize, 16usize, 4usize) } else { (16, 8, 2) };
            let nqs = c1 + c2;
            for b in 0..nblk {
                let blk = &src[b * bb..b * bb + bb];
                scales[b] = u16::from_le_bytes([blk[nqs + nqh], blk[nqs + nqh + 1]]);
                let dst = &mut wbuf[b * (gw >> 2)..(b + 1) * (gw >> 2)];
                let mut o = 0usize;
                for &(j0, clen) in &[(0usize, c1), (c1, c2)] {
                    for m in 0..clen {
                        let raw = blk[j0 + m];
                        let mut tr = [0u8; 5];
                        for nn in 0..5 { tr[nn] = (((raw.wrapping_mul(POW3[nn]) as u16) * 3) >> 8) as u8; }
                        if encode_trit5(tr) != raw { return None; }
                        for nn in 0..5 {
                            let e = o + nn * clen + m;
                            dst[e >> 2] |= tr[nn] << (2 * (e & 3));
                        }
                    }
                    o += 5 * clen;
                }
                for m in 0..nqh {
                    let raw = blk[nqs + m];
                    let mut tr = [0u8; 4];
                    for nn in 0..4 { tr[nn] = (((raw.wrapping_mul(POW3[nn]) as u16) * 3) >> 8) as u8; }
                    if encode_trit4(tr) != raw { return None; }
                    for nn in 0..4 {
                        let e = o + nn * nqh + m;
                        dst[e >> 2] |= tr[nn] << (2 * (e & 3));
                    }
                }
            }
        }
    }
    Some((scales, wbuf))
}

fn pack_ternary(kind: Tern, ne0: usize, rows: usize, scales: &[u16], wbuf: &[u8], dst: &mut [u8]) {
    let n = rows * ne0;
    let gw = kind.group_weights();
    let bb = kind.block_bytes();
    let nblk = n / gw;
    if kind == Tern::TQ2 { dst[..nblk * bb].fill(0); }
    match kind {
        Tern::I8Tern => {
            for b in 0..(n >> 2) {
                let v = wbuf[b];
                for sub in 0..4 {
                    let sym = (v >> (2 * sub)) & 3;
                    dst[b * 4 + sub] = ((sym as i8) - 1) as u8;
                }
            }
        }
        Tern::U8Tern => {
            for b in 0..(n >> 2) {
                let v = wbuf[b];
                for sub in 0..4 {
                    dst[b * 4 + sub] = (v >> (2 * sub)) & 3;
                }
            }
        }
        Tern::I2S => {
            for b in 0..nblk {
                let src = &wbuf[b * 32..b * 32 + 32];
                let blk = &mut dst[b * 32..b * 32 + 32];
                for m in 0..32 {
                    let sh = 2 * (m & 3);
                    let idx = m >> 2;
                    let v0 = (src[idx] >> sh) & 3;
                    let v1 = (src[8 + idx] >> sh) & 3;
                    let v2 = (src[16 + idx] >> sh) & 3;
                    let v3 = (src[24 + idx] >> sh) & 3;
                    blk[m] = (v0 << 6) | (v1 << 4) | (v2 << 2) | v3;
                }
            }
        }
        Tern::Q2G64 => {
            for b in 0..nblk {
                let blk = &mut dst[b * 18..b * 18 + 18];
                blk[..2].copy_from_slice(&scales[b].to_le_bytes());
                blk[2..18].copy_from_slice(&wbuf[b * 16..b * 16 + 16]);
            }
        }
        Tern::Q2G128 | Tern::PQ2 => {
            for b in 0..nblk {
                let blk = &mut dst[b * 34..b * 34 + 34];
                blk[..2].copy_from_slice(&scales[b].to_le_bytes());
                blk[2..34].copy_from_slice(&wbuf[b * 32..b * 32 + 32]);
            }
        }
        Tern::TQ2 => {
            for b in 0..nblk {
                let src = &wbuf[b * 64..b * 64 + 64];
                let blk = &mut dst[b * 66..b * 66 + 66];
                for half in 0..2 {
                    for l in 0..4 {
                        for m in 0..32 {
                            let e = half * 128 + l * 32 + m;
                            let sym = (src[e >> 2] >> (2 * (e & 3))) & 3;
                            blk[half * 32 + m] |= sym << (2 * l);
                        }
                    }
                }
                blk[64..66].copy_from_slice(&scales[b].to_le_bytes());
            }
        }
        Tern::TQ1 | Tern::PTQ1 => {
            let (c1, c2, nqh) = if kind == Tern::TQ1 { (32usize, 16usize, 4usize) } else { (16, 8, 2) };
            let nqs = c1 + c2;
            for b in 0..nblk {
                let src = &wbuf[b * (gw >> 2)..(b + 1) * (gw >> 2)];
                let blk = &mut dst[b * bb..b * bb + bb];
                let mut o = 0usize;
                for &(j0, clen) in &[(0usize, c1), (c1, c2)] {
                    for m in 0..clen {
                        let mut tr = [0u8; 5];
                        for nn in 0..5 {
                            let e = o + nn * clen + m;
                            tr[nn] = (src[e >> 2] >> (2 * (e & 3))) & 3;
                        }
                        blk[j0 + m] = encode_trit5(tr);
                    }
                    o += 5 * clen;
                }
                for m in 0..nqh {
                    let mut tr = [0u8; 4];
                    for nn in 0..4 {
                        let e = o + nn * nqh + m;
                        tr[nn] = (src[e >> 2] >> (2 * (e & 3))) & 3;
                    }
                    blk[nqs + m] = encode_trit4(tr);
                }
                blk[nqs + nqh..nqs + nqh + 2].copy_from_slice(&scales[b].to_le_bytes());
            }
        }
    }
}

// ============================================================================
// 6. Tensor Planner (GGUF + Safetensors, including 1D Flattened Ternary)
// ============================================================================

#[derive(Clone, Copy)]
enum Plan {
    Ternary(Tern, usize, usize, u64), // kind, ne0, rows, payload_bytes
    F16Matrix(usize, usize, u64),     // ne0, rows, payload_bytes (F16 or BF16 2D matrix)
    U16Seq(u64),
    F32Seq(u64),
    Q4K(u64),
    Q6K(u64),
    Bytes,
}

fn infer_1d_ne0(n: u64, gw: usize) -> Option<(usize, usize)> {
    const CANDS: [u64; 10] = [12288, 9216, 6144, 4096, 3072, 2048, 1024, 512, 256, 128];
    for &c in &CANDS {
        if c >= gw as u64 && c % (gw as u64) == 0 && n % c == 0 {
            let rows = n / c;
            if rows >= 256 && rows <= (1u64 << 24) {
                return Some((c as usize, rows as usize));
            }
        }
    }
    None
}

fn plan(t: &Tensor, align: usize) -> Plan {
    let Some(n) = t.dims.iter().try_fold(1u64, |a, &d| d.checked_mul(a)) else { return Plan::Bytes; };
    if n == 0 { return Plan::Bytes; }
    let ne0_raw = t.dims.first().copied().unwrap_or(0);
    let tern_2d = |g: usize| -> Option<(usize, usize)> {
        if t.dims.len() >= 2 {
            if ne0_raw > 0 && ne0_raw % (g as u64) == 0 && ne0_raw <= (1u64 << 24) {
                let r = n / ne0_raw;
                if r > 0 && r <= (1u64 << 24) { return Some((ne0_raw as usize, r as usize)); }
            }
            None
        } else {
            infer_1d_ne0(n, g)
        }
    };
    match t.ty {
        36 => {
            if let Some((ne0, rows)) = tern_2d(128) {
                let pb = (n / 128) * 32;
                if pb <= t.size { return Plan::Ternary(Tern::I2S, ne0, rows, pb); }
            }
            Plan::Bytes
        }
        42 => {
            let pb64 = if n % 64 == 0 { Some((n / 64) * 18) } else { None };
            let pb128 = if n % 128 == 0 { Some((n / 128) * 34) } else { None };
            let m64 = pb64.map_or(false, |b| b <= t.size && align_up_u64(b, align as u64) == Some(t.size));
            let m128 = pb128.map_or(false, |b| b <= t.size && align_up_u64(b, align as u64) == Some(t.size));
            if m128 && !m64 {
                if let Some((ne0, rows)) = tern_2d(128) { return Plan::Ternary(Tern::Q2G128, ne0, rows, pb128.unwrap()); }
            } else if m64 && !m128 {
                if let Some((ne0, rows)) = tern_2d(64) { return Plan::Ternary(Tern::Q2G64, ne0, rows, pb64.unwrap()); }
            }
            Plan::Bytes
        }
        142 => {
            if let Some((ne0, rows)) = tern_2d(128) {
                let pb = (n / 128) * 34;
                if pb <= t.size { return Plan::Ternary(Tern::PQ2, ne0, rows, pb); }
            }
            Plan::Bytes
        }
        34 => {
            if let Some((ne0, rows)) = tern_2d(256) {
                let pb = (n / 256) * 54;
                if pb <= t.size { return Plan::Ternary(Tern::TQ1, ne0, rows, pb); }
            }
            Plan::Bytes
        }
        35 => {
            if let Some((ne0, rows)) = tern_2d(256) {
                let pb = (n / 256) * 66;
                if pb <= t.size { return Plan::Ternary(Tern::TQ2, ne0, rows, pb); }
            }
            Plan::Bytes
        }
        143 => {
            if let Some((ne0, rows)) = tern_2d(128) {
                let pb = (n / 128) * 28;
                if pb <= t.size { return Plan::Ternary(Tern::PTQ1, ne0, rows, pb); }
            }
            Plan::Bytes
        }
        1001 => {
            if let Some((ne0, rows)) = tern_2d(4) {
                if n <= t.size { return Plan::Ternary(Tern::I8Tern, ne0, rows, n); }
            }
            Plan::Bytes
        }
        1002 => {
            if let Some((ne0, rows)) = tern_2d(4) {
                if n <= t.size { return Plan::Ternary(Tern::U8Tern, ne0, rows, n); }
            }
            Plan::Bytes
        }
        1 | 30 => {
            if t.dims.len() == 2 && ne0_raw >= 4 && ne0_raw % 4 == 0 && ne0_raw <= 65536
                && (n / ne0_raw) >= 1024 && (n / ne0_raw) <= (1u64 << 24)
                && n.checked_mul(2).map_or(false, |b| b <= t.size)
            {
                Plan::F16Matrix(ne0_raw as usize, (n / ne0_raw) as usize, n * 2)
            } else if n.checked_mul(2).map_or(false, |b| b <= t.size) {
                Plan::U16Seq(n * 2)
            } else {
                Plan::Bytes
            }
        }
        0 if n.checked_mul(4).map_or(false, |b| b <= t.size) => Plan::F32Seq(n * 4),
        12 if ne0_raw > 0 && ne0_raw % 256 == 0 && n % 256 == 0 && (n / 256).checked_mul(144).map_or(false, |b| b <= t.size) => Plan::Q4K((n / 256) * 144),
        14 if ne0_raw > 0 && ne0_raw % 256 == 0 && n % 256 == 0 && (n / 256).checked_mul(210).map_or(false, |b| b <= t.size) => Plan::Q6K((n / 256) * 210),
        _ => Plan::Bytes,
    }
}

// ============================================================================
// 7. Fast Row-Banded F16 / BF16 Matrix Coder (Flat 256-Symbol LUTs + Adaptive b0)
// ============================================================================

fn pack_nibbles(vals: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; (vals.len() + 1) / 2];
    for (i, &v) in vals.iter().enumerate() { out[i >> 1] |= (v & 15) << ((i & 1) * 4); }
    out
}

fn unpack_nibbles(packed: &[u8], n: usize) -> Vec<u8> {
    assert!(packed.len() == (n + 1) / 2, "corrupt nibble length");
    if n & 1 == 1 {
        assert!((packed[packed.len() - 1] >> 4) == 0, "non-canonical odd nibble");
    }
    let mut out = vec![0u8; n];
    for i in 0..n { out[i] = (packed[i >> 1] >> ((i & 1) * 4)) & 15; }
    out
}

fn pack_bits1(flips: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; (flips.len() + 7) / 8];
    for (i, &f) in flips.iter().enumerate() {
        if f != 0 { out[i >> 3] |= 1u8 << (i & 7); }
    }
    out
}

fn unpack_bits1(packed: &[u8], n: usize) -> Vec<u8> {
    assert!(packed.len() == (n + 7) / 8, "corrupt bitset length");
    let rem = n & 7;
    if rem != 0 {
        assert!((packed[packed.len() - 1] >> rem) == 0, "non-canonical trailing bitset bits");
    }
    let mut out = vec![0u8; n];
    for i in 0..n {
        if ((packed[i >> 3] >> (i & 7)) & 1) != 0 { out[i] = 0x80; }
    }
    out
}

fn f16_sub_stripes(br: usize) -> usize {
    if br >= 256 { 8 } else if br >= 64 { 4 } else { 1 }
}

fn encode_f16_matrix_streaming(
    f: &mut File,
    t: &Tensor,
    ne0: usize,
    rows: usize,
    pb: u64,
    out: &mut impl Write,
    nthreads: usize,
) -> usize {
    let nbands = (rows + F16_BAND_ROWS - 1) / F16_BAND_ROWS;
    // Pass 1 (streaming): compute global per-row exponent sum AND per-column exponent/sign stats across all bands.
    let mut col_exp_sum = vec![0u64; ne0];
    let mut col_neg_cnt = vec![0u64; ne0];
    let mut row_exp_sum = vec![0u32; rows];
    let mut band_buf = vec![0u8; F16_BAND_ROWS.min(rows) * ne0 * 2];
    f.seek(SeekFrom::Start(t.start)).expect("seek f16 pass1");
    for bi in 0..nbands {
        let r0 = bi * F16_BAND_ROWS;
        let br = (rows - r0).min(F16_BAND_ROWS);
        let blen = br * ne0 * 2;
        f.read_exact(&mut band_buf[..blen]).expect("read f16 pass1");
        for i in 0..br {
            let off = i * ne0 * 2;
            let mut rs = 0u32;
            for j in 0..ne0 {
                let b1 = band_buf[off + j * 2 + 1];
                let e = ((b1 >> 2) & 31) as u32;
                rs += e;
                col_exp_sum[j] += e as u64;
                col_neg_cnt[j] += (b1 >> 7) as u64;
            }
            row_exp_sum[r0 + i] = rs;
        }
    }
    // Global 16-bucket row labels (matches full-matrix quantile distribution across all streaming bands!).
    let mut row_ord: Vec<usize> = (0..rows).collect();
    row_ord.sort_by_key(|&i| (row_exp_sum[i], i));
    let mut all_rlab = vec![0u8; rows];
    for (rank, &i) in row_ord.iter().enumerate() { all_rlab[i] = (rank * ROW_LABELS / rows) as u8; }
    drop(row_ord);
    drop(row_exp_sum);

    // Classify columns into 16 classes: 8 exp-rank buckets x 2 sign-polarization strength buckets.
    let mut col_sign_flip = vec![0u8; ne0];
    let mut col_pol = vec![0u64; ne0];
    for j in 0..ne0 {
        let neg = col_neg_cnt[j];
        let pos = (rows as u64) - neg;
        if neg > pos { col_sign_flip[j] = 0x80; }
        col_pol[j] = neg.max(pos);
    }
    let mut exp_ord: Vec<usize> = (0..ne0).collect();
    exp_ord.sort_by_key(|&j| (col_exp_sum[j], j));
    let mut exp_bkt = vec![0u8; ne0];
    for (rank, &j) in exp_ord.iter().enumerate() { exp_bkt[j] = (rank * 8 / ne0) as u8; }
    let mut col_class = vec![0u8; ne0];
    for eb in 0..8u8 {
        let mut cols: Vec<usize> = (0..ne0).filter(|&j| exp_bkt[j] == eb).collect();
        cols.sort_by_key(|&j| (col_pol[j], j));
        let half = cols.len() / 2;
        for (idx, &j) in cols.iter().enumerate() {
            col_class[j] = eb * 2 + if idx >= half { 1 } else { 0 };
        }
    }

    // Pass 2 (streaming): accumulate global 256-context b1 histograms across all bands.
    let mut b1_counts = vec![[0u64; 256]; F16_CTXS];
    f.seek(SeekFrom::Start(t.start)).expect("seek f16 pass2");
    for bi in 0..nbands {
        let r0 = bi * F16_BAND_ROWS;
        let br = (rows - r0).min(F16_BAND_ROWS);
        let blen = br * ne0 * 2;
        f.read_exact(&mut band_buf[..blen]).expect("read f16 pass2");
        let rlab = &all_rlab[r0..r0 + br];
        for i in 0..br {
            let rbase = (rlab[i] as usize) * COL_CLASSES;
            let off = i * ne0 * 2;
            for j in 0..ne0 {
                let ctx = rbase + col_class[j] as usize;
                let sym = (band_buf[off + j * 2 + 1] ^ col_sign_flip[j]) as usize;
                b1_counts[ctx][sym] += 1;
            }
        }
    }
    let b1_tabs: Vec<EncTab256> = b1_counts.iter().map(EncTab256::from_counts).collect();

    // Write F16 tensor header: tag=0, col_class nibbles, col_sign_flip bits, 256 freq tables.
    let mut thdr = Vec::new();
    thdr.push(0u8);
    thdr.extend_from_slice(&pack_nibbles(&col_class));
    thdr.extend_from_slice(&pack_bits1(&col_sign_flip));
    for tab in &b1_tabs { write_freq256(&mut thdr, &tab.freq); }
    let mut written = 0usize;
    out.write_all(&(thdr.len() as u64).to_le_bytes()).expect("write f16 thdr len");
    out.write_all(&thdr).expect("write f16 thdr");
    written += 8 + thdr.len();

    // Pass 3 (streaming): encode each row band in parallel across sub-stripes and write immediately.
    f.seek(SeekFrom::Start(t.start)).expect("seek f16 pass3");
    let tail_len = (t.size - pb) as usize;
    let mut tail_buf = vec![0u8; tail_len];
    for bi in 0..nbands {
        let r0 = bi * F16_BAND_ROWS;
        let br = (rows - r0).min(F16_BAND_ROWS);
        let blen = br * ne0 * 2;
        f.read_exact(&mut band_buf[..blen]).expect("read f16 pass3");
        let is_last_band = bi + 1 == nbands;
        if is_last_band && tail_len > 0 {
            f.read_exact(&mut tail_buf).expect("read f16 tail");
        }
        let rlab = &all_rlab[r0..r0 + br];

        // Decide adaptive lo_mode for this band: raw vs flat 256-symbol rANS.
        let mut b0_counts = [0u64; 256];
        for i in 0..(br * ne0) { b0_counts[band_buf[i * 2] as usize] += 1; }
        let b0_tab = EncTab256::from_counts(&b0_counts);
        // Estimate compressed bits for b0 using b0_tab.freq
        let mut b0_est_bits = 0.0f64;
        for s in 0..256 {
            if b0_counts[s] > 0 {
                b0_est_bits += (b0_counts[s] as f64) * (12.0 - (b0_tab.freq[s] as f64).log2());
            }
        }
        let lo_mode = if (b0_est_bits / 8.0) + 1024.0 < (br * ne0) as f64 { 1u8 } else { 0u8 };

        let nsub = f16_sub_stripes(br);
        let mut sub_outs: Vec<Vec<u8>> = vec![Vec::new(); nsub];
        let band_slice = &band_buf[..blen];
        let rlab_ref = &rlab;
        let col_class_ref = &col_class;
        let col_flip_ref = &col_sign_flip;
        let b1_tabs_ref = &b1_tabs;
        let b0_tab_ref = &b0_tab;
        let tail_ref = &tail_buf;

        let next = AtomicUsize::new(0);
        let sub_ptr = sub_outs.as_mut_ptr() as usize;
        std::thread::scope(|sc| for _ in 0..nthreads.min(nsub) {
            sc.spawn(|| loop {
                let si = next.fetch_add(1, Ordering::Relaxed);
                if si >= nsub { break; }
                let sr0 = (si * br) / nsub;
                let sr1 = ((si + 1) * br) / nsub;
                let srows = sr1 - sr0;
                let mut b1_enc = Enc12::new();
                for i in sr0..sr1 {
                    let rbase = (rlab_ref[i] as usize) * COL_CLASSES;
                    let off = i * ne0 * 2;
                    for j in 0..ne0 {
                        let ctx = rbase + col_class_ref[j] as usize;
                        let sym = (band_slice[off + j * 2 + 1] ^ col_flip_ref[j]) as usize;
                        let tab = &b1_tabs_ref[ctx];
                        b1_enc.put(tab.cum[sym], tab.freq[sym]);
                    }
                }
                let b1_r = b1_enc.finish();
                let mut sub = Vec::new();
                if lo_mode == 0 {
                    sub.reserve(srows * ne0 + b1_r.len() + 8);
                    for i in sr0..sr1 {
                        let off = i * ne0 * 2;
                        for j in 0..ne0 { sub.push(band_slice[off + j * 2]); }
                    }
                    sub.extend_from_slice(&b1_r);
                } else {
                    let mut b0_enc = Enc12::new();
                    for i in sr0..sr1 {
                        let off = i * ne0 * 2;
                        for j in 0..ne0 {
                            let b0 = band_slice[off + j * 2] as usize;
                            b0_enc.put(b0_tab_ref.cum[b0], b0_tab_ref.freq[b0]);
                        }
                    }
                    let b0_r = b0_enc.finish();
                    sub.reserve(8 + b0_r.len() + b1_r.len());
                    sub.extend_from_slice(&(b0_r.len() as u64).to_le_bytes());
                    sub.extend_from_slice(&b0_r);
                    sub.extend_from_slice(&b1_r);
                }
                if is_last_band && si + 1 == nsub && !tail_ref.is_empty() {
                    let tp = encode_plane(tail_ref);
                    sub.extend_from_slice(&(tp.len() as u64).to_le_bytes());
                    sub.extend_from_slice(&tp);
                }
                unsafe { *(sub_ptr as *mut Vec<u8>).add(si) = sub; }
            });
        });

        let mut bstream = Vec::new();
        bstream.push(0u8); // band_tag 0 = coded
        bstream.extend_from_slice(&pack_nibbles(&rlab));
        bstream.push(lo_mode);
        if lo_mode == 1 { write_freq256(&mut bstream, &b0_tab.freq); }
        for s in &sub_outs {
            bstream.extend_from_slice(&(s.len() as u64).to_le_bytes());
            bstream.extend_from_slice(s);
        }
        let raw_total = blen + if is_last_band { tail_len } else { 0 };
        if bstream.len() >= 1 + raw_total {
            bstream.clear();
            bstream.reserve(1 + raw_total);
            bstream.push(2u8); // band_tag 2 = raw
            bstream.extend_from_slice(&band_buf[..blen]);
            if is_last_band && tail_len > 0 {
                bstream.extend_from_slice(&tail_buf);
            }
        }
        out.write_all(&(bstream.len() as u64).to_le_bytes()).expect("write f16 band len");
        out.write_all(&bstream).expect("write f16 band");
        written += 8 + bstream.len();
    }
    written
}

fn decode_f16_matrix_streaming(
    inp: &mut impl Read,
    t: &Tensor,
    ne0: usize,
    rows: usize,
    pb: u64,
    out: &mut impl Write,
    hasher: &mut StreamingHash64,
    nthreads: usize,
) {
    let thdr_len = read_u64_le(inp) as usize;
    assert!(thdr_len >= 1 && thdr_len <= (16 << 20), "corrupt F16 tensor header length");
    let mut thdr = vec![0u8; thdr_len];
    inp.read_exact(&mut thdr).expect("truncated F16 tensor header");
    let tag = thdr[0];
    assert!(tag == 0, "corrupt F16 tensor tag");
    let cc_bytes = (ne0 + 1) / 2;
    let cf_bytes = (ne0 + 7) / 8;
    assert!(thdr.len() >= 1 + cc_bytes + cf_bytes, "truncated F16 column tables");
    let col_class = unpack_nibbles(&thdr[1..1 + cc_bytes], ne0);
    let col_flip = unpack_bits1(&thdr[1 + cc_bytes..1 + cc_bytes + cf_bytes], ne0);
    let mut p = 1 + cc_bytes + cf_bytes;
    let mut b1_flat: Vec<u32> = vec![0u32; F16_CTXS * (SCALE as usize)];
    for ci in 0..F16_CTXS {
        let freq = read_freq256(&thdr, &mut p);
        let lut = build_lut256(&freq);
        b1_flat[ci * (SCALE as usize)..(ci + 1) * (SCALE as usize)].copy_from_slice(&*lut);
    }
    let col_lut_off: Vec<usize> = col_class.iter().map(|&c| (c as usize) << SCALE_BITS).collect();
    assert!(p == thdr.len(), "trailing bytes in F16 tensor header");

    let nbands = (rows + F16_BAND_ROWS - 1) / F16_BAND_ROWS;
    let tail_len = (t.size - pb) as usize;
    let mut band_out = vec![0u8; F16_BAND_ROWS.min(rows) * ne0 * 2];

    for bi in 0..nbands {
        let r0 = bi * F16_BAND_ROWS;
        let br = (rows - r0).min(F16_BAND_ROWS);
        let blen = br * ne0 * 2;
        let is_last_band = bi + 1 == nbands;

        let bstream_len = read_u64_le(inp) as usize;
        let raw_total = blen + if is_last_band { tail_len } else { 0 };
        assert!(bstream_len >= 1 && bstream_len <= raw_total + (4 << 20), "corrupt F16 band length");
        let mut bstream = vec![0u8; bstream_len];
        inp.read_exact(&mut bstream).expect("truncated F16 band");

        if bstream[0] == 2 {
            assert!(bstream.len() == 1 + raw_total, "corrupt raw F16 band");
            hasher.update(&bstream[1..1 + blen], nthreads);
            out.write_all(&bstream[1..1 + blen]).expect("write raw f16 band");
            if is_last_band && tail_len > 0 {
                hasher.update(&bstream[1 + blen..], nthreads);
                out.write_all(&bstream[1 + blen..]).expect("write raw f16 tail");
            }
            continue;
        }
        assert!(bstream[0] == 0, "corrupt F16 band tag");

        let rl_bytes = (br + 1) / 2;
        assert!(bstream.len() >= 1 + rl_bytes + 1, "truncated F16 band header");
        let rlab = unpack_nibbles(&bstream[1..1 + rl_bytes], br);
        let lo_mode = bstream[1 + rl_bytes];
        assert!(lo_mode <= 1, "corrupt F16 lo_mode");
        let mut bp = 1 + rl_bytes + 1;
        let b0_lut = if lo_mode == 1 {
            let freq = read_freq256(&bstream, &mut bp);
            Some(build_lut256(&freq))
        } else {
            None
        };

        let nsub = f16_sub_stripes(br);
        let mut subs: Vec<&[u8]> = Vec::with_capacity(nsub);
        for _ in 0..nsub {
            assert!(bstream.len() - bp >= 8, "truncated F16 sub-stripe len");
            let slen = usize::try_from(u64::from_le_bytes(bstream[bp..bp + 8].try_into().unwrap())).expect("sub len");
            bp += 8;
            assert!(slen <= bstream.len() - bp, "corrupt F16 sub-stripe len");
            subs.push(&bstream[bp..bp + slen]);
            bp += slen;
        }
        assert!(bp == bstream.len(), "trailing bytes in F16 band");

        let mut tail_out = if is_last_band && tail_len > 0 { vec![0u8; tail_len] } else { Vec::new() };
        let dst_ptr = band_out.as_mut_ptr() as usize;
        let tail_ptr = tail_out.as_mut_ptr() as usize;
        let next = AtomicUsize::new(0);
        let subs_ref = &subs;
        let rlab_ref = &rlab;
        let clo_ref = &col_lut_off;
        let cf_ref = &col_flip;
        let b1_flat_ref = &b1_flat;
        let b0_lut_ref = b0_lut.as_deref();

        std::thread::scope(|sc| for _ in 0..nthreads.min(nsub) {
            sc.spawn(|| loop {
                let si = next.fetch_add(1, Ordering::Relaxed);
                if si >= nsub { break; }
                let sr0 = (si * br) / nsub;
                let sr1 = ((si + 1) * br) / nsub;
                let srows = sr1 - sr0;
                let sp_slice = subs_ref[si];
                let raw_lo_len = srows * ne0;
                let (b0_raw, mut b0_dec, mut b1_dec) = if lo_mode == 0 {
                    assert!(sp_slice.len() >= raw_lo_len, "truncated F16 raw b0");
                    let (rlo, rest) = sp_slice.split_at(raw_lo_len);
                    (Some(rlo), None, Dec12::new(rest))
                } else {
                    assert!(sp_slice.len() >= 8, "truncated F16 b0_r len");
                    let b0_len = usize::try_from(u64::from_le_bytes(sp_slice[..8].try_into().unwrap())).expect("b0_r len");
                    assert!(b0_len <= sp_slice.len() - 8, "corrupt F16 b0_r len");
                    let b0_s = &sp_slice[8..8 + b0_len];
                    let rest = &sp_slice[8 + b0_len..];
                    (None, Some(Dec12::new(b0_s)), Dec12::new(rest))
                };

                let dst_base = dst_ptr as *mut u8;
                let mut lo_pos = 0usize;
                for i in sr0..sr1 {
                    let rbase = (rlab_ref[i] as usize) << 16;
                    let row_off = i * ne0 * 2;
                    let mut j = 0usize;
                    while j + 4 <= ne0 {
                        let b1v = b1_dec.dec4_flat(
                            b1_flat_ref,
                            rbase + clo_ref[j],
                            rbase + clo_ref[j + 1],
                            rbase + clo_ref[j + 2],
                            rbase + clo_ref[j + 3],
                        );
                        let b0v = if let Some(rlo) = b0_raw {
                            let v = [rlo[lo_pos], rlo[lo_pos + 1], rlo[lo_pos + 2], rlo[lo_pos + 3]];
                            lo_pos += 4;
                            v
                        } else {
                            let bl = b0_lut_ref.unwrap();
                            b0_dec.as_mut().unwrap().dec4_lut([bl, bl, bl, bl])
                        };
                        unsafe {
                            let p = dst_base.add(row_off + j * 2);
                            *p.add(0) = b0v[0]; *p.add(1) = b1v[0] ^ cf_ref[j];
                            *p.add(2) = b0v[1]; *p.add(3) = b1v[1] ^ cf_ref[j + 1];
                            *p.add(4) = b0v[2]; *p.add(5) = b1v[2] ^ cf_ref[j + 2];
                            *p.add(6) = b0v[3]; *p.add(7) = b1v[3] ^ cf_ref[j + 3];
                        }
                        j += 4;
                    }
                }
                if let Some(ref b0d) = b0_dec { b0d.finish(); }
                if is_last_band && si + 1 == nsub && tail_len > 0 {
                    assert!(b1_dec.x == [RANS_L; LANES], "corrupt F16 b1 stream before tail");
                    let rem = &b1_dec.buf[b1_dec.pos..];
                    assert!(rem.len() >= 8, "truncated F16 tail length");
                    let tplen = usize::try_from(u64::from_le_bytes(rem[..8].try_into().unwrap())).expect("tail len");
                    assert!(rem.len() == 8 + tplen, "corrupt F16 tail length");
                    let tdst = unsafe { std::slice::from_raw_parts_mut(tail_ptr as *mut u8, tail_len) };
                    decode_plane(&rem[8..], tdst);
                } else {
                    b1_dec.finish();
                }
            });
        });

        hasher.update(&band_out[..blen], nthreads);
        out.write_all(&band_out[..blen]).expect("write f16 band");
        if is_last_band && tail_len > 0 {
            hasher.update(&tail_out, nthreads);
            out.write_all(&tail_out).expect("write f16 tail");
        }
    }
}

// ============================================================================
// 8. Fast 2-Pass Log-Odds + Single-Pass Ternary Band Coder
// ============================================================================

struct SignModel { k: usize, qa: Vec<i8>, qb: Vec<i8> }

fn isqrt_table(k: usize) -> Vec<u8> {
    let n = k * 32 * 32 + 1;
    let mut t = vec![0u8; n];
    let mut r = 0usize;
    for (v, slot) in t.iter_mut().enumerate() {
        while (r + 1) * (r + 1) <= v { r += 1; }
        *slot = r.min(47) as u8;
    }
    t
}

fn orthonormalize(m: &mut [f32], n: usize) {
    for c in 0..KMAX {
        for p in 0..c {
            let mut d = 0f64;
            for i in 0..n { d += m[i * KMAX + c] as f64 * m[i * KMAX + p] as f64; }
            for i in 0..n { m[i * KMAX + c] -= d as f32 * m[i * KMAX + p]; }
        }
        let mut s = 0f64;
        for i in 0..n { s += (m[i * KMAX + c] as f64).powi(2); }
        let inv = if s > 1e-60 { (1.0 / s.sqrt()) as f32 } else { 0.0 };
        for i in 0..n { m[i * KMAX + c] *= inv; }
    }
}

const fn build_byte_sign() -> [[f32; 4]; 256] {
    let mut t = [[0.0f32; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut sub = 0usize;
        while sub < 4 {
            let sym = (b >> (2 * sub)) & 3;
            t[b][sub] = if sym == 2 { 1.0 } else if sym == 0 { -1.0 } else { 0.0 };
            sub += 1;
        }
        b += 1;
    }
    t
}
const BYTE_SIGN: [[f32; 4]; 256] = build_byte_sign();

fn mul_rows(r0: usize, r1: usize, row_bytes: usize, wbuf: &[u8], q: &[f32], y_slice: &mut [f32]) {
    for i in r0..r1 {
        let mut acc = [0.0f32; KMAX];
        let row = &wbuf[i * row_bytes..(i + 1) * row_bytes];
        for (jb, &wb) in row.iter().enumerate() {
            if wb == 0x55 { continue; }
            let s = BYTE_SIGN[wb as usize];
            let j0 = (jb << 2) * KMAX;
            let q4 = &q[j0..j0 + 4 * KMAX];
            for t in 0..KMAX {
                acc[t] += s[0] * q4[t]
                    + s[1] * q4[KMAX + t]
                    + s[2] * q4[2 * KMAX + t]
                    + s[3] * q4[3 * KMAX + t];
            }
        }
        y_slice[(i - r0) * KMAX..(i - r0 + 1) * KMAX].copy_from_slice(&acc);
    }
}

fn mul_t_rows(r0: usize, r1: usize, row_bytes: usize, wbuf: &[u8], y: &[f32], ql: &mut [f32]) {
    const TILE_JB: usize = 128;
    let mut jb0 = 0usize;
    while jb0 < row_bytes {
        let jb1 = (jb0 + TILE_JB).min(row_bytes);
        for i in r0..r1 {
            let yr = &y[i * KMAX..(i + 1) * KMAX];
            let row = &wbuf[i * row_bytes + jb0..i * row_bytes + jb1];
            for (djb, &wb) in row.iter().enumerate() {
                if wb == 0x55 { continue; }
                let s = BYTE_SIGN[wb as usize];
                let j0 = ((jb0 + djb) << 2) * KMAX;
                let q4 = &mut ql[j0..j0 + 4 * KMAX];
                for t in 0..KMAX {
                    let yv = yr[t];
                    q4[t] += s[0] * yv;
                    q4[KMAX + t] += s[1] * yv;
                    q4[2 * KMAX + t] += s[2] * yv;
                    q4[3 * KMAX + t] += s[3] * yv;
                }
            }
        }
        jb0 = jb1;
    }
}

fn sign_factors(ne0: usize, rows: usize, wbuf: &[u8], nthreads: usize) -> (Vec<f32>, Vec<f32>) {
    let row_bytes = ne0 >> 2;
    let nth = nthreads.max(1).min(rows.max(1));
    let mul = |q: &[f32], y: &mut [f32]| {
        if nth <= 1 || rows < 256 {
            mul_rows(0, rows, row_bytes, wbuf, q, y);
            return;
        }
        let y_ptr = y.as_mut_ptr() as usize;
        std::thread::scope(|sc| for ti in 0..nth {
            let r0 = (ti * rows) / nth;
            let r1 = ((ti + 1) * rows) / nth;
            sc.spawn(move || {
                let y_slice = unsafe {
                    std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(r0 * KMAX), (r1 - r0) * KMAX)
                };
                mul_rows(r0, r1, row_bytes, wbuf, q, y_slice);
            });
        });
    };
    let mul_t = |y: &[f32], q: &mut [f32]| {
        if nth <= 1 || rows < 256 {
            q.fill(0.0);
            mul_t_rows(0, rows, row_bytes, wbuf, y, q);
            return;
        }
        let mut locals: Vec<Vec<f32>> = vec![Vec::new(); nth];
        let lptr = locals.as_mut_ptr() as usize;
        std::thread::scope(|sc| for ti in 0..nth {
            let r0 = (ti * rows) / nth;
            let r1 = ((ti + 1) * rows) / nth;
            sc.spawn(move || {
                let mut ql = vec![0f32; ne0 * KMAX];
                mul_t_rows(r0, r1, row_bytes, wbuf, y, &mut ql);
                unsafe { *(lptr as *mut Vec<f32>).add(ti) = ql; }
            });
        });
        q.fill(0.0);
        for ql in &locals {
            for idx in 0..q.len() { q[idx] += ql[idx]; }
        }
    };
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut q: Vec<f32> = (0..ne0 * KMAX).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / 8388608.0) - 1.0
    }).collect();
    let mut y = vec![0f32; rows * KMAX];
    orthonormalize(&mut q, ne0);
    for _ in 0..4 {
        mul(&q, &mut y);
        orthonormalize(&mut y, rows);
        mul_t(&y, &mut q);
        orthonormalize(&mut q, ne0);
    }
    mul(&q, &mut y);
    let mut g = [[0f64; KMAX]; KMAX];
    for i in 0..rows {
        for a in 0..KMAX {
            for b in 0..KMAX { g[a][b] += y[i * KMAX + a] as f64 * y[i * KMAX + b] as f64; }
        }
    }
    let mut v = [[0f64; KMAX]; KMAX];
    for a in 0..KMAX { v[a][a] = 1.0; }
    for _ in 0..30 {
        for p in 0..KMAX {
            for r in p + 1..KMAX {
                if g[p][r].abs() < 1e-12 { continue; }
                let th = 0.5 * (2.0 * g[p][r]).atan2(g[p][p] - g[r][r]);
                let (cs, sn) = (th.cos(), th.sin());
                for t in 0..KMAX { let (x, z) = (g[t][p], g[t][r]); g[t][p] = cs * x + sn * z; g[t][r] = -sn * x + cs * z; }
                for t in 0..KMAX { let (x, z) = (g[p][t], g[r][t]); g[p][t] = cs * x + sn * z; g[r][t] = -sn * x + cs * z; }
                for t in 0..KMAX { let (x, z) = (v[t][p], v[t][r]); v[t][p] = cs * x + sn * z; v[t][r] = -sn * x + cs * z; }
            }
        }
    }
    let mut order: Vec<usize> = (0..KMAX).collect();
    order.sort_by(|&a, &b| g[b][b].partial_cmp(&g[a][a]).unwrap());
    let rotate = |m: &[f32], n: usize| -> Vec<f32> {
        let mut o = vec![0f32; n * KMAX];
        for i in 0..n {
            for (c, &src_c) in order.iter().enumerate() {
                let mut s = 0f64;
                for t in 0..KMAX { s += m[i * KMAX + t] as f64 * v[t][src_c]; }
                o[i * KMAX + c] = s as f32;
            }
        }
        o
    };
    (rotate(&y, rows), rotate(&q, ne0))
}

fn quantize_factors(m: &[f32], n: usize, k: usize) -> Vec<i8> {
    let mut o = vec![0i8; n * k];
    for c in 0..k {
        let mx = (0..n).fold(0f32, |a, i| a.max(m[i * KMAX + c].abs()));
        if mx > 0.0 {
            for i in 0..n { o[i * k + c] = (m[i * KMAX + c] / mx * 31.0).round() as i8; }
        }
    }
    o
}

// Scales coder for u16 f16 scales: hi byte via FlatLut256, lo byte adaptive (0=raw, 1=FlatLut256, 2=16-ctx by hi).
fn encode_u16_scales(scales: &[u16]) -> Vec<u8> {
    let n = scales.len();
    let mut hi = vec![0u8; n];
    let mut lo = vec![0u8; n];
    let mut hi_cnt = [0u64; 256];
    for (i, &sc) in scales.iter().enumerate() {
        let b = sc.to_le_bytes();
        lo[i] = b[0];
        hi[i] = b[1];
        hi_cnt[b[1] as usize] += 1;
    }
    let hi_enc = encode_plane(&hi);
    let lo_plain = encode_plane(&lo);

    // Try 16-context lo conditioned on top-15 most frequent hi bytes (+ bucket 15 = other).
    let mut hi_ord: Vec<usize> = (0..256).filter(|&s| hi_cnt[s] > 0).collect();
    hi_ord.sort_by(|&a, &b| hi_cnt[b].cmp(&hi_cnt[a]).then(a.cmp(&b)));
    let mut hi_map = [15u8; 256];
    let mut top15 = [0u8; 15];
    let ntop = hi_ord.len().min(15);
    for r in 0..ntop {
        top15[r] = hi_ord[r] as u8;
        hi_map[hi_ord[r]] = r as u8;
    }
    let mut ctx_cnt = [[0u64; 256]; 16];
    for i in 0..n { ctx_cnt[hi_map[hi[i] as usize] as usize][lo[i] as usize] += 1; }
    let ctx_tabs: Vec<EncTab256> = ctx_cnt.iter().map(EncTab256::from_counts).collect();
    let mut lo_ctx = Vec::new();
    lo_ctx.push(2u8);
    lo_ctx.push(ntop as u8);
    lo_ctx.extend_from_slice(&top15[..ntop]);
    for tab in &ctx_tabs { write_freq256(&mut lo_ctx, &tab.freq); }
    let mut e = Enc12::new();
    for i in 0..n {
        let tab = &ctx_tabs[hi_map[hi[i] as usize] as usize];
        let s = lo[i] as usize;
        e.put(tab.cum[s], tab.freq[s]);
    }
    lo_ctx.extend_from_slice(&e.finish());

    let lo_best = if lo_ctx.len() < lo_plain.len() { lo_ctx } else { lo_plain };
    let mut out = Vec::with_capacity(8 + hi_enc.len() + lo_best.len());
    out.extend_from_slice(&(hi_enc.len() as u64).to_le_bytes());
    out.extend_from_slice(&hi_enc);
    out.extend_from_slice(&lo_best);
    out
}

fn decode_u16_scales(comp: &[u8], n: usize) -> Vec<u16> {
    assert!(comp.len() >= 8, "truncated scales header");
    let hi_len = usize::try_from(u64::from_le_bytes(comp[..8].try_into().unwrap())).expect("scales hi len");
    assert!(hi_len <= comp.len() - 8, "corrupt scales hi len");
    let mut hi = vec![0u8; n];
    decode_plane(&comp[8..8 + hi_len], &mut hi);
    let lo_comp = &comp[8 + hi_len..];
    assert!(!lo_comp.is_empty(), "empty scales lo stream");
    let mut lo = vec![0u8; n];
    if lo_comp[0] <= 1 {
        decode_plane(lo_comp, &mut lo);
    } else {
        assert!(lo_comp[0] == 2 && lo_comp.len() >= 2, "corrupt scales lo mode");
        let ntop = lo_comp[1] as usize;
        assert!((1..=15).contains(&ntop) && lo_comp.len() >= 2 + ntop, "corrupt scales ntop");
        let mut hi_map = [15u8; 256];
        for r in 0..ntop {
            let hb = lo_comp[2 + r] as usize;
            assert!(hi_map[hb] == 15, "duplicate scales top hi byte");
            hi_map[hb] = r as u8;
        }
        let mut p = 2 + ntop;
        let mut luts: Vec<Box<[u32; SCALE as usize]>> = Vec::with_capacity(16);
        for _ in 0..16 {
            let freq = read_freq256(lo_comp, &mut p);
            luts.push(build_lut256(&freq));
        }
        let mut d = Dec12::new(&lo_comp[p..]);
        let mut i = 0usize;
        while i + 4 <= n {
            let l0: &[u32; 4096] = &luts[hi_map[hi[i] as usize] as usize];
            let l1: &[u32; 4096] = &luts[hi_map[hi[i + 1] as usize] as usize];
            let l2: &[u32; 4096] = &luts[hi_map[hi[i + 2] as usize] as usize];
            let l3: &[u32; 4096] = &luts[hi_map[hi[i + 3] as usize] as usize];
            let v = d.dec4_lut([l0, l1, l2, l3]);
            lo[i..i + 4].copy_from_slice(&v);
            i += 4;
        }
        while i < n {
            lo[i] = d.dec_lut(&luts[hi_map[hi[i] as usize] as usize]);
            i += 1;
        }
        d.finish();
    }
    let mut scales = vec![0u16; n];
    for i in 0..n { scales[i] = u16::from_le_bytes([lo[i], hi[i]]); }
    scales
}

fn tern_sub_stripes(srows: usize) -> usize {
    if srows >= 256 { 8 } else if srows >= 64 { 4 } else { 1 }
}

fn sign_hist_rows_k<const K: usize>(
    r0: usize,
    r1: usize,
    row_bytes: usize,
    zmode: u8,
    rq: &[i8],
    cq: &[i8],
    all_cols_live: bool,
    wbuf: &[u8],
    qa: &[i8],
    qb: &[i8],
    isq: &[u8],
) -> ([u64; SIGN_CTX], [u64; SIGN_CTX]) {
    let mut ln = [0u64; SIGN_CTX];
    let mut lt = [0u64; SIGN_CTX];
    let isq_ptr = isq.as_ptr();
    let qb_ptr = qb.as_ptr();
    for i in r0..r1 {
        if zmode == 0 && rq[i] == 127 { continue; }
        let mut a = [0i32; K];
        let a_base = i * K;
        for t in 0..K { a[t] = qa[a_base + t] as i32; }
        let row = &wbuf[i * row_bytes..(i + 1) * row_bytes];
        for (jb, &wb) in row.iter().enumerate() {
            if wb == 0x55 { continue; }
            let j0 = jb << 2;
            for sub in 0..4 {
                let sym = (wb >> (2 * sub)) & 3;
                if sym == 1 { continue; }
                let j = j0 | sub;
                if !all_cols_live && cq[j] == 127 { continue; }
                let mut r = 0i32;
                let qb_off = j * K;
                for t in 0..K {
                    r += a[t] * unsafe { *qb_ptr.add(qb_off + t) } as i32;
                }
                let s = unsafe { *isq_ptr.add(r.unsigned_abs() as usize) } as usize;
                let ctx = if r < 0 { 47 - s } else { 47 + s };
                lt[ctx] += 1;
                ln[ctx] += (sym == 0) as u64;
            }
        }
    }
    (ln, lt)
}

fn sign_hist_rows(
    r0: usize,
    r1: usize,
    row_bytes: usize,
    zmode: u8,
    rq: &[i8],
    cq: &[i8],
    all_cols_live: bool,
    wbuf: &[u8],
    k: usize,
    qa: &[i8],
    qb: &[i8],
    isq: &[u8],
) -> ([u64; SIGN_CTX], [u64; SIGN_CTX]) {
    match k {
        1 => sign_hist_rows_k::<1>(r0, r1, row_bytes, zmode, rq, cq, all_cols_live, wbuf, qa, qb, isq),
        2 => sign_hist_rows_k::<2>(r0, r1, row_bytes, zmode, rq, cq, all_cols_live, wbuf, qa, qb, isq),
        4 => sign_hist_rows_k::<4>(r0, r1, row_bytes, zmode, rq, cq, all_cols_live, wbuf, qa, qb, isq),
        8 => sign_hist_rows_k::<8>(r0, r1, row_bytes, zmode, rq, cq, all_cols_live, wbuf, qa, qb, isq),
        _ => unreachable!(),
    }
}

fn encode_ternary_band(
    kind: Tern,
    ne0: usize,
    srows: usize,
    scales: &[u16],
    wbuf: &[u8],
    tail: &[u8],
    allow_sign: bool,
    nthreads: usize,
) -> Vec<u8> {
    let row_bytes = ne0 >> 2;
    let n = srows * ne0;
    let mut rz = vec![0u32; srows];
    let mut cz = vec![0u32; ne0];
    let mut tz = 0u64;
    for i in 0..srows {
        let row = &wbuf[i * row_bytes..(i + 1) * row_bytes];
        let mut rcnt = 0u32;
        for (jb, &b) in row.iter().enumerate() {
            let z0 = ((b & 3) == 1) as u32;
            let z1 = (((b >> 2) & 3) == 1) as u32;
            let z2 = (((b >> 4) & 3) == 1) as u32;
            let z3 = (((b >> 6) & 3) == 1) as u32;
            rcnt += z0 + z1 + z2 + z3;
            let j0 = jb << 2;
            cz[j0] += z0;
            cz[j0 + 1] += z1;
            cz[j0 + 2] += z2;
            cz[j0 + 3] += z3;
        }
        rz[i] = rcnt;
        tz += rcnt as u64;
    }

    // Quantize per-row, per-col, and global zero log-odds (step 0.125; 127 = dead all-zero).
    let pg = (tz as f64 + 0.5) / (n as f64 + 1.0);
    let glob_q = ((pg / (1.0 - pg)).ln() / 0.125).round().clamp(-64.0, 63.0) as i8;
    let mut row_q = vec![0i8; srows];
    let mut col_q = vec![0i8; ne0];
    for i in 0..srows {
        if rz[i] as usize == ne0 {
            row_q[i] = 127;
        } else {
            let pr = (rz[i] as f64 + 0.5) / (ne0 as f64 + 1.0);
            row_q[i] = ((pr / (1.0 - pr)).ln() / 0.125).round().clamp(-64.0, 63.0) as i8;
        }
    }
    let mut all_cols_live = true;
    for j in 0..ne0 {
        if cz[j] as usize == srows {
            col_q[j] = 127;
            all_cols_live = false;
        } else {
            let pc = (cz[j] as f64 + 0.5) / (srows as f64 + 1.0);
            col_q[j] = ((pc / (1.0 - pc)).ln() / 0.125).round().clamp(-64.0, 63.0) as i8;
        }
    }

    // Price mode 0 (row+col) vs mode 1 (col-only) with padded fixed-point log2 LUTs.
    let zlp = zero_log_pad();
    let mut b1_q16 = 0u64;
    for j in 0..ne0 {
        let c = col_q[j];
        if c == 127 { continue; }
        let idx = (c as i32 + 256) as usize;
        let zc = cz[j] as u64;
        b1_q16 += zc * (zlp.z[idx] as u64) + ((srows as u64) - zc) * (zlp.nz[idx] as u64);
    }
    let mut b0_q16 = 0u64;
    let gqi = glob_q as i32;
    let zp = zlp.z.as_ptr();
    let nzp = zlp.nz.as_ptr();
    let cqp = col_q.as_ptr();
    for i in 0..srows {
        if row_q[i] == 127 { continue; }
        let base_ri = (row_q[i] as i32 - gqi) + 256;
        let row = &wbuf[i * row_bytes..(i + 1) * row_bytes];
        if all_cols_live {
            for (jb, &wb) in row.iter().enumerate() {
                let j0 = jb << 2;
                unsafe {
                    let i0 = (base_ri + *cqp.add(j0) as i32) as usize;
                    let i1 = (base_ri + *cqp.add(j0 + 1) as i32) as usize;
                    let i2 = (base_ri + *cqp.add(j0 + 2) as i32) as usize;
                    let i3 = (base_ri + *cqp.add(j0 + 3) as i32) as usize;
                    b0_q16 += (if (wb & 3) == 1 { *zp.add(i0) } else { *nzp.add(i0) }) as u64;
                    b0_q16 += (if ((wb >> 2) & 3) == 1 { *zp.add(i1) } else { *nzp.add(i1) }) as u64;
                    b0_q16 += (if ((wb >> 4) & 3) == 1 { *zp.add(i2) } else { *nzp.add(i2) }) as u64;
                    b0_q16 += (if ((wb >> 6) & 3) == 1 { *zp.add(i3) } else { *nzp.add(i3) }) as u64;
                }
            }
        } else {
            for (jb, &wb) in row.iter().enumerate() {
                let j0 = jb << 2;
                for sub in 0..4 {
                    let c = col_q[j0 + sub];
                    if c == 127 { continue; }
                    let idx = (base_ri + c as i32) as usize;
                    let is_z = ((wb >> (2 * sub)) & 3) == 1;
                    b0_q16 += (if is_z { zlp.z[idx] } else { zlp.nz[idx] }) as u64;
                }
            }
        }
    }
    let b0_bits = (b0_q16 as f64) / 65536.0;
    let b1_bits = (b1_q16 as f64) / 65536.0;
    let rq_u8: Vec<u8> = row_q.iter().map(|&v| v as u8).collect();
    let cq_u8: Vec<u8> = col_q.iter().map(|&v| v as u8).collect();
    let rq_enc = encode_plane(&rq_u8);
    let cq_enc = encode_plane(&cq_u8);
    let zmode = if b1_bits < b0_bits + (rq_enc.len() as f64) * 8.0 { 1u8 } else { 0u8 };
    let used_glob_q = if zmode == 1 { 0i8 } else { glob_q };

    // Choose sign rank k in {0, 1, 2, 4, 8}. Only run SVD if there are enough nonzero weights.
    let nz_cnt = (n as u64) - tz;
    let mut best_k = 0usize;
    let mut best_bits = nz_cnt as f64;
    let mut best_m = SignModel { k: 0, qa: Vec::new(), qb: Vec::new() };
    let mut best_qa_enc = Vec::new();
    let mut best_qb_enc = Vec::new();
    let mut best_sign_p12 = [2048u16; SIGN_CTX];

    if allow_sign && nz_cnt > 4096 && srows >= 16 && ne0 >= 16 {
        let (fa, fb) = sign_factors(ne0, srows, wbuf, nthreads);
        let min_gain = (n / 800).max(16384);
        let rq_s = &row_q;
        let cq_s = &col_q;
        let nth_s = nthreads.max(1).min(srows);
        // Probe k = 8 first: if even rank-8 raw sign entropy gain < min_gain, skip smaller ranks.
        for &k in &[8usize, 4, 2, 1] {
            let qa = quantize_factors(&fa, srows, k);
            let qb = quantize_factors(&fb, ne0, k);
            let isq = isqrt_table(k);
            let (neg_c, tot_c) = if nth_s <= 1 || srows < 256 {
                sign_hist_rows(0, srows, row_bytes, zmode, rq_s, cq_s, all_cols_live, wbuf, k, &qa, &qb, &isq)
            } else {
                let mut part_neg = vec![[0u64; SIGN_CTX]; nth_s];
                let mut part_tot = vec![[0u64; SIGN_CTX]; nth_s];
                let pn_ptr = part_neg.as_mut_ptr() as usize;
                let pt_ptr = part_tot.as_mut_ptr() as usize;
                let qa_r = &qa;
                let qb_r = &qb;
                let isq_r = &isq;
                std::thread::scope(|sc| for ti in 0..nth_s {
                    let r0 = (ti * srows) / nth_s;
                    let r1 = ((ti + 1) * srows) / nth_s;
                    sc.spawn(move || {
                        let (ln, lt) = sign_hist_rows(r0, r1, row_bytes, zmode, rq_s, cq_s, all_cols_live, wbuf, k, qa_r, qb_r, isq_r);
                        unsafe {
                            *(pn_ptr as *mut [u64; SIGN_CTX]).add(ti) = ln;
                            *(pt_ptr as *mut [u64; SIGN_CTX]).add(ti) = lt;
                        }
                    });
                });
                let mut neg = [0u64; SIGN_CTX];
                let mut tot = [0u64; SIGN_CTX];
                for ti in 0..nth_s {
                    for c in 0..SIGN_CTX { neg[c] += part_neg[ti][c]; tot[c] += part_tot[ti][c]; }
                }
                (neg, tot)
            };
            let mut sp12 = [2048u16; SIGN_CTX];
            let mut sbits = 0.0f64;
            for ctx in 0..SIGN_CTX {
                let p = if tot_c[ctx] == 0 {
                    2048u16
                } else {
                    (((neg_c[ctx] as f64 + 0.5) / (tot_c[ctx] as f64 + 1.0) * 4096.0).round() as i32).clamp(1, 4095) as u16
                };
                sp12[ctx] = p;
                let pf = (p as f64) / 4096.0;
                if neg_c[ctx] > 0 { sbits -= (neg_c[ctx] as f64) * pf.log2(); }
                let pos = tot_c[ctx] - neg_c[ctx];
                if pos > 0 { sbits -= (pos as f64) * (1.0 - pf).log2(); }
            }
            if k == 8 && (nz_cnt as f64) - sbits < (min_gain as f64) * 8.0 {
                break;
            }
            let qa_b: Vec<u8> = qa.iter().map(|&v| (v as i32 + 31) as u8).collect();
            let qb_b: Vec<u8> = qb.iter().map(|&v| (v as i32 + 31) as u8).collect();
            let qa_enc = encode_plane(&qa_b);
            let qb_enc = encode_plane(&qb_b);
            let side = (qa_enc.len() + qb_enc.len() + SIGN_CTX * 2 + min_gain) as f64 * 8.0;
            if sbits + side < best_bits {
                best_bits = sbits + side;
                best_k = k;
                best_m = SignModel { k, qa, qb };
                best_qa_enc = qa_enc;
                best_qb_enc = qb_enc;
                best_sign_p12 = sp12;
            }
        }
    }

    let nsub = tern_sub_stripes(srows);
    let mut sub_outs: Vec<Vec<u8>> = vec![Vec::new(); nsub];
    let isq = if best_k > 0 { isqrt_table(best_k) } else { Vec::new() };
    let tp = tern_pad();
    let encode_sub = |si: usize, e: &mut Enc12| {
        let sr0 = (si * srows) / nsub;
        let sr1 = ((si + 1) * srows) / nsub;
        let gq = used_glob_q as i32;
        if best_k == 0 {
            let tpp = tp.as_ptr();
            let cqp = col_q.as_ptr();
            for i in sr0..sr1 {
                if zmode == 0 && row_q[i] == 127 { continue; }
                let base_ri = (if zmode == 0 { row_q[i] as i32 - gq } else { 0 }) + 256;
                let row = &wbuf[i * row_bytes..(i + 1) * row_bytes];
                if all_cols_live {
                    for (jb, &wb) in row.iter().enumerate() {
                        let j0 = jb << 2;
                        unsafe {
                            e.put_tern_p(wb & 3, *tpp.add((base_ri + *cqp.add(j0) as i32) as usize));
                            e.put_tern_p((wb >> 2) & 3, *tpp.add((base_ri + *cqp.add(j0 + 1) as i32) as usize));
                            e.put_tern_p((wb >> 4) & 3, *tpp.add((base_ri + *cqp.add(j0 + 2) as i32) as usize));
                            e.put_tern_p((wb >> 6) & 3, *tpp.add((base_ri + *cqp.add(j0 + 3) as i32) as usize));
                        }
                    }
                } else {
                    for (jb, &wb) in row.iter().enumerate() {
                        let j0 = jb << 2;
                        for sub in 0..4 {
                            let c = col_q[j0 + sub];
                            if c == 127 { continue; }
                            let idx = (base_ri + c as i32) as usize;
                            e.put_tern_p((wb >> (2 * sub)) & 3, tp[idx]);
                        }
                    }
                }
            }
        } else {
            for i in sr0..sr1 {
                if zmode == 0 && row_q[i] == 127 { continue; }
                let base_ri = (if zmode == 0 { row_q[i] as i32 - gq } else { 0 }) + 256;
                let row = &wbuf[i * row_bytes..(i + 1) * row_bytes];
                for (jb, &wb) in row.iter().enumerate() {
                    let j0 = jb << 2;
                    for sub in 0..4 {
                        let c = col_q[j0 + sub];
                        if c == 127 { continue; }
                        let is_z = ((wb >> (2 * sub)) & 3) == 1;
                        e.put_bin(is_z, tp[(base_ri + c as i32) as usize].pz);
                    }
                }
            }
            let k = best_m.k;
            for i in sr0..sr1 {
                if zmode == 0 && row_q[i] == 127 { continue; }
                let a = &best_m.qa[i * k..(i + 1) * k];
                let row = &wbuf[i * row_bytes..(i + 1) * row_bytes];
                for (jb, &wb) in row.iter().enumerate() {
                    if wb == 0x55 { continue; }
                    for sub in 0..4 {
                        let sym = (wb >> (2 * sub)) & 3;
                        if sym == 1 { continue; }
                        let j = (jb << 2) | sub;
                        if !all_cols_live && col_q[j] == 127 { continue; }
                        let mut r = 0i32;
                        for t in 0..k { r += a[t] as i32 * best_m.qb[j * k + t] as i32; }
                        let s = isq[r.unsigned_abs() as usize] as usize;
                        let ctx = if r < 0 { 47 - s } else { 47 + s };
                        e.put_bin(sym == 0, best_sign_p12[ctx]);
                    }
                }
            }
        }
    };

    let sub_est = ((srows + nsub - 1) / nsub) * ne0;
    if nthreads <= 1 || nsub <= 1 {
        let mut e = Enc12::with_capacity(sub_est);
        for si in 0..nsub {
            encode_sub(si, &mut e);
            sub_outs[si] = e.take_out();
        }
    } else {
        let next = AtomicUsize::new(0);
        let sub_ptr = sub_outs.as_mut_ptr() as usize;
        let encode_sub_ref = &encode_sub;
        std::thread::scope(|sc| for _ in 0..nthreads.min(nsub) {
            sc.spawn(|| {
                let mut e = Enc12::with_capacity(sub_est);
                loop {
                    let si = next.fetch_add(1, Ordering::Relaxed);
                    if si >= nsub { break; }
                    encode_sub_ref(si, &mut e);
                    let r = e.take_out();
                    unsafe { *(sub_ptr as *mut Vec<u8>).add(si) = r; }
                }
            });
        });
    }

    let mut out = Vec::new();
    out.push(0u8); // tag 0 = structured ternary
    out.push(zmode);
    out.push(best_k as u8);
    out.push(used_glob_q as u8);
    out.extend_from_slice(&(cq_enc.len() as u64).to_le_bytes());
    out.extend_from_slice(&cq_enc);
    if zmode == 0 {
        out.extend_from_slice(&(rq_enc.len() as u64).to_le_bytes());
        out.extend_from_slice(&rq_enc);
    }
    if best_k > 0 {
        out.extend_from_slice(&(best_qa_enc.len() as u64).to_le_bytes());
        out.extend_from_slice(&best_qa_enc);
        out.extend_from_slice(&(best_qb_enc.len() as u64).to_le_bytes());
        out.extend_from_slice(&best_qb_enc);
        for &p in &best_sign_p12 { out.extend_from_slice(&p.to_le_bytes()); }
    }
    if kind.has_scales() {
        let sc_enc = encode_u16_scales(scales);
        out.extend_from_slice(&(sc_enc.len() as u64).to_le_bytes());
        out.extend_from_slice(&sc_enc);
    }
    for s in &sub_outs {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s);
    }
    if !tail.is_empty() {
        let tp = encode_plane(tail);
        out.extend_from_slice(&(tp.len() as u64).to_le_bytes());
        out.extend_from_slice(&tp);
    }
    out
}

fn decode_ternary_band(
    kind: Tern,
    ne0: usize,
    srows: usize,
    comp: &[u8],
    band_dst: &mut [u8],
    tail_dst: &mut [u8],
    nthreads: usize,
) {
    assert!(!comp.is_empty(), "empty ternary band");
    let tag = comp[0];
    if tag == 2 {
        assert!(comp.len() == 1 + band_dst.len() + tail_dst.len(), "corrupt raw ternary band");
        band_dst.copy_from_slice(&comp[1..1 + band_dst.len()]);
        if !tail_dst.is_empty() {
            tail_dst.copy_from_slice(&comp[1 + band_dst.len()..]);
        }
        return;
    }
    assert!(tag == 0 && comp.len() >= 4, "corrupt ternary band header");
    let zmode = comp[1];
    let k = comp[2] as usize;
    let glob_q = comp[3] as i8;
    assert!(zmode <= 1, "invalid zmode");
    assert!(matches!(k, 0 | 1 | 2 | 4 | 8), "non-canonical sign rank");
    assert!(zmode == 0 || glob_q == 0, "non-canonical glob_q for zmode 1");
    assert!((-64..=63).contains(&glob_q), "glob_q out of range");

    let mut p = 4usize;
    let take_slice = |p: &mut usize| -> &[u8] {
        assert!(comp.len() - *p >= 8, "truncated ternary section len");
        let len = usize::try_from(u64::from_le_bytes(comp[*p..*p + 8].try_into().unwrap())).expect("sec len");
        *p += 8;
        assert!(len <= comp.len() - *p, "corrupt ternary section len");
        let s = &comp[*p..*p + len];
        *p += len;
        s
    };

    let mut cq_u8 = vec![0u8; ne0];
    decode_plane(take_slice(&mut p), &mut cq_u8);
    let col_q: Vec<i8> = cq_u8.into_iter().map(|v| {
        let x = v as i8;
        assert!(x == 127 || (-64..=63).contains(&x), "col_q out of range");
        x
    }).collect();

    let row_q: Vec<i8> = if zmode == 0 {
        let mut rq_u8 = vec![0u8; srows];
        decode_plane(take_slice(&mut p), &mut rq_u8);
        rq_u8.into_iter().map(|v| {
            let x = v as i8;
            assert!(x == 127 || (-64..=63).contains(&x), "row_q out of range");
            x
        }).collect()
    } else {
        vec![0i8; srows]
    };

    let (qa, qb, sign_p12) = if k > 0 {
        let mut qa_b = vec![0u8; srows * k];
        let mut qb_b = vec![0u8; ne0 * k];
        decode_plane(take_slice(&mut p), &mut qa_b);
        decode_plane(take_slice(&mut p), &mut qb_b);
        let qa: Vec<i8> = qa_b.into_iter().map(|v| { assert!(v <= 62, "qa out of range"); (v as i32 - 31) as i8 }).collect();
        let qb: Vec<i8> = qb_b.into_iter().map(|v| { assert!(v <= 62, "qb out of range"); (v as i32 - 31) as i8 }).collect();
        assert!(comp.len() - p >= SIGN_CTX * 2, "truncated sign_p12");
        let mut sp12 = [0u16; SIGN_CTX];
        for c in 0..SIGN_CTX {
            let v = u16::from_le_bytes([comp[p], comp[p + 1]]);
            p += 2;
            assert!((1..=4095).contains(&v), "sign_p12 out of range");
            sp12[c] = v;
        }
        (qa, qb, sp12)
    } else {
        (Vec::new(), Vec::new(), [2048u16; SIGN_CTX])
    };

    let nblk = (srows * ne0) / kind.group_weights();
    let scales = if kind.has_scales() {
        decode_u16_scales(take_slice(&mut p), nblk)
    } else {
        Vec::new()
    };

    let nsub = tern_sub_stripes(srows);
    let mut subs: Vec<&[u8]> = Vec::with_capacity(nsub);
    for _ in 0..nsub { subs.push(take_slice(&mut p)); }
    if !tail_dst.is_empty() {
        decode_plane(take_slice(&mut p), tail_dst);
    }
    assert!(p == comp.len(), "trailing bytes in ternary band");

    let row_bytes = ne0 >> 2;
    let mut col4_all_live = vec![false; row_bytes];
    for jb in 0..row_bytes {
        let j0 = jb << 2;
        col4_all_live[jb] = col_q[j0] != 127 && col_q[j0 + 1] != 127 && col_q[j0 + 2] != 127 && col_q[j0 + 3] != 127;
    }

    let isq = if k > 0 { isqrt_table(k) } else { Vec::new() };
    let gw = kind.group_weights();
    let bb = kind.block_bytes();
    let bdst_ptr = band_dst.as_mut_ptr() as usize;
    let next = AtomicUsize::new(0);
    let subs_ref = &subs;
    let rq_ref = &row_q;
    let cq_ref = &col_q;
    let c4_ref = &col4_all_live;
    let qa_ref = &qa;
    let qb_ref = &qb;
    let sp12_ref = &sign_p12;
    let isq_ref = &isq;
    let sc_ref = &scales;

    std::thread::scope(|sc| for _ in 0..nthreads.min(nsub) {
        sc.spawn(|| loop {
            let si = next.fetch_add(1, Ordering::Relaxed);
            if si >= nsub { break; }
            let sr0 = (si * srows) / nsub;
            let sr1 = ((si + 1) * srows) / nsub;
            let sub_rows = sr1 - sr0;
            let mut wbuf = vec![0u8; sub_rows * row_bytes];
            let mut d = Dec12::new(subs_ref[si]);
            let gq = glob_q as i32;

            if k == 0 {
                let tp = tern_pad();
                for i in sr0..sr1 {
                    let lr = i - sr0;
                    let rbase = lr * row_bytes;
                    if zmode == 0 && rq_ref[i] == 127 {
                        wbuf[rbase..rbase + row_bytes].fill(0x55);
                        continue;
                    }
                    let base_ri = (if zmode == 0 { rq_ref[i] as i32 - gq } else { 0 }) + 256;
                    for jb in 0..row_bytes {
                        let j0 = jb << 2;
                        if c4_ref[jb] {
                            unsafe {
                                let t0 = *tp.get_unchecked((base_ri + *cq_ref.get_unchecked(j0) as i32) as usize);
                                let t1 = *tp.get_unchecked((base_ri + *cq_ref.get_unchecked(j0 + 1) as i32) as usize);
                                let t2 = *tp.get_unchecked((base_ri + *cq_ref.get_unchecked(j0 + 2) as i32) as usize);
                                let t3 = *tp.get_unchecked((base_ri + *cq_ref.get_unchecked(j0 + 3) as i32) as usize);
                                wbuf[rbase + jb] = d.dec4_tern_packed([t0, t1, t2, t3]);
                            }
                        } else {
                            let mut acc = 0u8;
                            for sub in 0..4 {
                                let c = cq_ref[j0 + sub];
                                let sym = if c == 127 {
                                    1u8
                                } else {
                                    d.dec_tern(tp[(base_ri + c as i32) as usize].pz)
                                };
                                acc |= sym << (2 * sub);
                            }
                            wbuf[rbase + jb] = acc;
                        }
                    }
                }
            } else {
                for i in sr0..sr1 {
                    let lr = i - sr0;
                    let rbase = lr * row_bytes;
                    if zmode == 0 && rq_ref[i] == 127 {
                        wbuf[rbase..rbase + row_bytes].fill(0x55);
                        continue;
                    }
                    let base_ri = (if zmode == 0 { rq_ref[i] as i32 - gq } else { 0 }) + 128;
                    for jb in 0..row_bytes {
                        let j0 = jb << 2;
                        if c4_ref[jb] {
                            let i0 = (base_ri + cq_ref[j0] as i32).clamp(0, 255) as usize;
                            let i1 = (base_ri + cq_ref[j0 + 1] as i32).clamp(0, 255) as usize;
                            let i2 = (base_ri + cq_ref[j0 + 2] as i32).clamp(0, 255) as usize;
                            let i3 = (base_ri + cq_ref[j0 + 3] as i32).clamp(0, 255) as usize;
                            let z = d.dec4_bin([
                                SIGMOID_P12[i0], SIGMOID_P12[i1], SIGMOID_P12[i2], SIGMOID_P12[i3],
                            ]);
                            wbuf[rbase + jb] = (if z[0] { 1 } else { 2 })
                                | ((if z[1] { 1 } else { 2 }) << 2)
                                | ((if z[2] { 1 } else { 2 }) << 4)
                                | ((if z[3] { 1 } else { 2 }) << 6);
                        } else {
                            let mut acc = 0u8;
                            for sub in 0..4 {
                                let c = cq_ref[j0 + sub];
                                let z = if c == 127 {
                                    true
                                } else {
                                    let idx = (base_ri + c as i32).clamp(0, 255) as usize;
                                    d.dec_bin(SIGMOID_P12[idx])
                                };
                                acc |= (if z { 1 } else { 2 }) << (2 * sub);
                            }
                            wbuf[rbase + jb] = acc;
                        }
                    }
                }
                let mut q_idx = [0usize; 4];
                let mut q_sh = [0u32; 4];
                let mut q_p = [0u16; 4];
                let mut q_len = 0usize;
                for i in sr0..sr1 {
                    if zmode == 0 && rq_ref[i] == 127 { continue; }
                    let lr = i - sr0;
                    let a = &qa_ref[i * k..(i + 1) * k];
                    let rbase = lr * row_bytes;
                    for jb in 0..row_bytes {
                        let cur_b = wbuf[rbase + jb];
                        if cur_b == 0x55 { continue; }
                        for sub in 0..4 {
                            let sh = (2 * sub) as u32;
                            if ((cur_b >> sh) & 3) == 1 { continue; }
                            let j = (jb << 2) | sub;
                            if cq_ref[j] == 127 { continue; }
                            let qb_off = j * k;
                            let mut r = 0i32;
                            for t in 0..k { r += a[t] as i32 * qb_ref[qb_off + t] as i32; }
                            let s = isq_ref[r.unsigned_abs() as usize] as usize;
                            let ctx = if r < 0 { 47 - s } else { 47 + s };
                            q_idx[q_len] = rbase + jb;
                            q_sh[q_len] = sh;
                            q_p[q_len] = sp12_ref[ctx];
                            q_len += 1;
                            if q_len == 4 {
                                let negs = d.dec4_bin(q_p);
                                for l in 0..4 {
                                    if negs[l] { wbuf[q_idx[l]] &= !(3u8 << q_sh[l]); }
                                }
                                q_len = 0;
                            }
                        }
                    }
                }
                for l in 0..q_len {
                    if d.dec_bin(q_p[l]) { wbuf[q_idx[l]] &= !(3u8 << q_sh[l]); }
                }
            }
            d.finish();

            let blk0 = (sr0 * ne0) / gw;
            let blk1 = (sr1 * ne0) / gw;
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut((bdst_ptr as *mut u8).add(blk0 * bb), (blk1 - blk0) * bb)
            };
            let sc_slice = if kind.has_scales() { &sc_ref[blk0..blk1] } else { &[][..] };
            pack_ternary(kind, ne0, sub_rows, sc_slice, &wbuf, dst_slice);
        });
    });
}

// ============================================================================
// 9. Supporting Tensor Encoders / Decoders (Flat Plane rANS, Bounded Bands)
// ============================================================================

fn encode_planes_chunk(planes: &[Vec<u8>], raw_fallback: &[u8]) -> Vec<u8> {
    let mut cand = Vec::new();
    cand.push(0u8);
    for pl in planes {
        let enc = encode_plane(pl);
        cand.extend_from_slice(&(enc.len() as u64).to_le_bytes());
        cand.extend_from_slice(&enc);
    }
    if !raw_fallback.is_empty() && cand.len() >= 1 + raw_fallback.len() {
        let mut raw = Vec::with_capacity(1 + raw_fallback.len());
        raw.push(2u8);
        raw.extend_from_slice(raw_fallback);
        raw
    } else {
        cand
    }
}

fn decode_planes_chunk(comp: &[u8], n_planes: usize, lens: &[usize], dst_raw: Option<&mut [u8]>) -> Option<Vec<Vec<u8>>> {
    assert!(!comp.is_empty(), "empty planes chunk");
    if comp[0] == 2 {
        let d = dst_raw.expect("raw fallback dst");
        assert!(comp.len() == 1 + d.len(), "corrupt raw planes chunk");
        d.copy_from_slice(&comp[1..]);
        return None;
    }
    assert!(comp[0] == 0, "corrupt planes chunk tag");
    let mut p = 1usize;
    let mut out = Vec::with_capacity(n_planes);
    for i in 0..n_planes {
        assert!(comp.len() - p >= 8, "truncated plane len");
        let slen = usize::try_from(u64::from_le_bytes(comp[p..p + 8].try_into().unwrap())).expect("plane len");
        p += 8;
        assert!(slen <= comp.len() - p, "corrupt plane len");
        let mut buf = vec![0u8; lens[i]];
        decode_plane(&comp[p..p + slen], &mut buf);
        p += slen;
        out.push(buf);
    }
    assert!(p == comp.len(), "trailing bytes in planes chunk");
    Some(out)
}

fn encode_u16_chunk(src: &[u8], pb: usize) -> Vec<u8> {
    let n = pb / 2;
    let mut lo = Vec::with_capacity(n);
    let mut hi = Vec::with_capacity(n);
    for v in src[..pb].chunks_exact(2) { lo.push(v[0]); hi.push(v[1]); }
    let tail = src[pb..].to_vec();
    encode_planes_chunk(&[hi, lo, tail], src)
}

fn decode_u16_chunk(comp: &[u8], pb: usize, dst: &mut [u8]) {
    let n = pb / 2;
    let tlen = dst.len() - pb;
    if let Some(pl) = decode_planes_chunk(comp, 3, &[n, n, tlen], Some(dst)) {
        for i in 0..n { dst[i * 2] = pl[1][i]; dst[i * 2 + 1] = pl[0][i]; }
        if tlen > 0 { dst[pb..].copy_from_slice(&pl[2]); }
    }
}

fn encode_f32_chunk(src: &[u8], pb: usize) -> Vec<u8> {
    let n = pb / 4;
    let mut b0 = Vec::with_capacity(n);
    let mut b1 = Vec::with_capacity(n);
    let mut b2 = Vec::with_capacity(n);
    let mut b3 = Vec::with_capacity(n);
    for v in src[..pb].chunks_exact(4) { b0.push(v[0]); b1.push(v[1]); b2.push(v[2]); b3.push(v[3]); }
    let tail = src[pb..].to_vec();
    encode_planes_chunk(&[b3, b2, b1, b0, tail], src)
}

fn decode_f32_chunk(comp: &[u8], pb: usize, dst: &mut [u8]) {
    let n = pb / 4;
    let tlen = dst.len() - pb;
    if let Some(pl) = decode_planes_chunk(comp, 5, &[n, n, n, n, tlen], Some(dst)) {
        for i in 0..n {
            dst[i * 4] = pl[3][i];
            dst[i * 4 + 1] = pl[2][i];
            dst[i * 4 + 2] = pl[1][i];
            dst[i * 4 + 3] = pl[0][i];
        }
        if tlen > 0 { dst[pb..].copy_from_slice(&pl[4]); }
    }
}

fn encode_q4k_chunk(src: &[u8], pb: usize) -> Vec<u8> {
    let nb = pb / 144;
    let mut d_hi = Vec::with_capacity(nb * 2);
    let mut d_lo = Vec::with_capacity(nb * 2);
    let mut sc = Vec::with_capacity(nb * 12);
    let mut qs = Vec::with_capacity(nb * 128);
    for blk in src[..pb].chunks_exact(144) {
        d_lo.push(blk[0]); d_hi.push(blk[1]);
        d_lo.push(blk[2]); d_hi.push(blk[3]);
        sc.extend_from_slice(&blk[4..16]);
        qs.extend_from_slice(&blk[16..144]);
    }
    let tail = src[pb..].to_vec();
    encode_planes_chunk(&[d_hi, d_lo, sc, qs, tail], src)
}

fn decode_q4k_chunk(comp: &[u8], pb: usize, dst: &mut [u8]) {
    let nb = pb / 144;
    let tlen = dst.len() - pb;
    if let Some(pl) = decode_planes_chunk(comp, 5, &[nb * 2, nb * 2, nb * 12, nb * 128, tlen], Some(dst)) {
        for (bi, blk) in dst[..pb].chunks_exact_mut(144).enumerate() {
            blk[0] = pl[1][bi * 2];     blk[1] = pl[0][bi * 2];
            blk[2] = pl[1][bi * 2 + 1]; blk[3] = pl[0][bi * 2 + 1];
            blk[4..16].copy_from_slice(&pl[2][bi * 12..(bi + 1) * 12]);
            blk[16..144].copy_from_slice(&pl[3][bi * 128..(bi + 1) * 128]);
        }
        if tlen > 0 { dst[pb..].copy_from_slice(&pl[4]); }
    }
}

fn encode_q6k_chunk(src: &[u8], pb: usize) -> Vec<u8> {
    let nb = pb / 210;
    let mut ql = Vec::with_capacity(nb * 128);
    let mut qh = Vec::with_capacity(nb * 64);
    let mut sc = Vec::with_capacity(nb * 16);
    let mut d_hi = Vec::with_capacity(nb);
    let mut d_lo = Vec::with_capacity(nb);
    for blk in src[..pb].chunks_exact(210) {
        ql.extend_from_slice(&blk[..128]);
        qh.extend_from_slice(&blk[128..192]);
        sc.extend_from_slice(&blk[192..208]);
        d_lo.push(blk[208]); d_hi.push(blk[209]);
    }
    let tail = src[pb..].to_vec();
    encode_planes_chunk(&[ql, qh, sc, d_hi, d_lo, tail], src)
}

fn decode_q6k_chunk(comp: &[u8], pb: usize, dst: &mut [u8]) {
    let nb = pb / 210;
    let tlen = dst.len() - pb;
    if let Some(pl) = decode_planes_chunk(comp, 6, &[nb * 128, nb * 64, nb * 16, nb, nb, tlen], Some(dst)) {
        for (bi, blk) in dst[..pb].chunks_exact_mut(210).enumerate() {
            blk[..128].copy_from_slice(&pl[0][bi * 128..(bi + 1) * 128]);
            blk[128..192].copy_from_slice(&pl[1][bi * 64..(bi + 1) * 64]);
            blk[192..208].copy_from_slice(&pl[2][bi * 16..(bi + 1) * 16]);
            blk[208] = pl[4][bi]; blk[209] = pl[3][bi];
        }
        if tlen > 0 { dst[pb..].copy_from_slice(&pl[5]); }
    }
}

// Header coder: parallel 256 KiB stripes using 16-context order-1 (prev >> 4) flat LUTs or raw.
fn encode_header_parallel(hdr_src: &[u8], nthreads: usize) -> Vec<u8> {
    if hdr_src.is_empty() { return Vec::new(); }
    let nstripes = (hdr_src.len() + HDR_STRIPE_BYTES - 1) / HDR_STRIPE_BYTES;
    let mut slots: Vec<Vec<u8>> = vec![Vec::new(); nstripes];
    let next = AtomicUsize::new(0);
    let sp = slots.as_mut_ptr() as usize;
    std::thread::scope(|s| for _ in 0..nthreads.min(nstripes) {
        s.spawn(|| loop {
            let si = next.fetch_add(1, Ordering::Relaxed);
            if si >= nstripes { break; }
            let p0 = si * HDR_STRIPE_BYTES;
            let p1 = ((si + 1) * HDR_STRIPE_BYTES).min(hdr_src.len());
            let slice = &hdr_src[p0..p1];
            let mut cnt = [[0u64; 256]; 16];
            let mut prev = 0usize;
            for &b in slice { cnt[prev][b as usize] += 1; prev = (b >> 4) as usize; }
            let tabs: Vec<EncTab256> = cnt.iter().map(EncTab256::from_counts).collect();
            let mut e = Enc12::new();
            let mut prev = 0usize;
            for &b in slice {
                let tab = &tabs[prev];
                e.put(tab.cum[b as usize], tab.freq[b as usize]);
                prev = (b >> 4) as usize;
            }
            let r = e.finish();
            let mut cand = Vec::new();
            cand.push(1u8);
            for tab in &tabs { write_freq256(&mut cand, &tab.freq); }
            cand.extend_from_slice(&r);
            let best = if cand.len() >= 1 + slice.len() {
                let mut raw = Vec::with_capacity(1 + slice.len());
                raw.push(0u8);
                raw.extend_from_slice(slice);
                raw
            } else {
                cand
            };
            unsafe { *(sp as *mut Vec<u8>).add(si) = best; }
        });
    });
    let mut out = Vec::new();
    for sb in slots {
        out.extend_from_slice(&(sb.len() as u64).to_le_bytes());
        out.extend_from_slice(&sb);
    }
    out
}

fn decode_header_parallel(comp: &[u8], hdr_end: usize, nthreads: usize) -> Vec<u8> {
    if hdr_end == 0 {
        assert!(comp.is_empty(), "non-empty header stream for zero header_end");
        return Vec::new();
    }
    let nstripes = (hdr_end + HDR_STRIPE_BYTES - 1) / HDR_STRIPE_BYTES;
    let mut slices = Vec::with_capacity(nstripes);
    let mut sp = 0usize;
    for _ in 0..nstripes {
        assert!(comp.len() - sp >= 8, "truncated header stripe table");
        let sub_len = usize::try_from(u64::from_le_bytes(comp[sp..sp + 8].try_into().unwrap())).expect("hdr stripe overflow");
        sp += 8;
        assert!(sub_len >= 1 && sub_len <= comp.len() - sp, "corrupt header stripe length");
        slices.push(&comp[sp..sp + sub_len]);
        sp += sub_len;
    }
    assert!(sp == comp.len(), "trailing bytes in header stream");

    let mut hdr = vec![0u8; hdr_end];
    let hdr_ptr = hdr.as_mut_ptr() as usize;
    let next = AtomicUsize::new(0);
    let slices_ref = &slices;
    std::thread::scope(|s| for _ in 0..nthreads.min(nstripes) {
        s.spawn(|| loop {
            let si = next.fetch_add(1, Ordering::Relaxed);
            if si >= nstripes { break; }
            let p0 = si * HDR_STRIPE_BYTES;
            let p1 = ((si + 1) * HDR_STRIPE_BYTES).min(hdr_end);
            let sc = slices_ref[si];
            let dst = unsafe { std::slice::from_raw_parts_mut((hdr_ptr as *mut u8).add(p0), p1 - p0) };
            if sc[0] == 0 {
                assert!(sc.len() == 1 + dst.len(), "corrupt raw header stripe");
                dst.copy_from_slice(&sc[1..]);
            } else {
                assert!(sc[0] == 1, "corrupt header stripe tag");
                let mut p = 1usize;
                let mut luts: Vec<Box<[u32; SCALE as usize]>> = Vec::with_capacity(16);
                for _ in 0..16 {
                    let freq = read_freq256(sc, &mut p);
                    luts.push(build_lut256(&freq));
                }
                let mut d = Dec12::new(&sc[p..]);
                let mut prev = 0usize;
                for b in dst.iter_mut() {
                    let v = d.dec_lut(&luts[prev]);
                    *b = v;
                    prev = (v >> 4) as usize;
                }
                d.finish();
            }
        });
    });
    hdr
}

// ============================================================================
// 10. Streaming Pack & Streaming Unpack (stdin/stdout `-` supported, bounded bands)
// ============================================================================

fn env_flag_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "no" | "off"),
        Err(_) => false,
    }
}

fn read_u64_le(r: &mut impl Read) -> u64 {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).expect("unexpected EOF reading u64");
    u64::from_le_bytes(b)
}

fn threads() -> usize {
    std::env::var("TERNZ_THREADS").ok().and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| (1..=256).contains(&n))
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get().clamp(1, 256)).unwrap_or(4))
}

fn generic_band_stride(pl: Plan) -> usize {
    match pl {
        Plan::U16Seq(_) => (GENERIC_BAND_BYTES / 2) * 2,
        Plan::F32Seq(_) => (GENERIC_BAND_BYTES / 4) * 4,
        Plan::Q4K(_) => (GENERIC_BAND_BYTES / 144) * 144,
        Plan::Q6K(_) => (GENERIC_BAND_BYTES / 210) * 210,
        _ => GENERIC_BAND_BYTES,
    }
}

enum PackJob {
    Ternary { ti: usize, kind: Tern, ne0: usize, srows: usize, sbytes: usize, is_last: bool, raw: Vec<u8> },
    U16 { ti: usize, pb: usize, raw: Vec<u8> },
    F32 { ti: usize, pb: usize, raw: Vec<u8> },
    Q4K { ti: usize, pb: usize, raw: Vec<u8> },
    Q6K { ti: usize, pb: usize, raw: Vec<u8> },
    Bytes { ti: usize, raw: Vec<u8> },
    EmptyBytes { ti: usize },
}

impl PackJob {
    fn ti(&self) -> usize {
        match *self {
            PackJob::Ternary { ti, .. }
            | PackJob::U16 { ti, .. }
            | PackJob::F32 { ti, .. }
            | PackJob::Q4K { ti, .. }
            | PackJob::Q6K { ti, .. }
            | PackJob::Bytes { ti, .. }
            | PackJob::EmptyBytes { ti } => ti,
        }
    }

    fn raw_len(&self) -> usize {
        match self {
            PackJob::Ternary { raw, .. }
            | PackJob::U16 { raw, .. }
            | PackJob::F32 { raw, .. }
            | PackJob::Q4K { raw, .. }
            | PackJob::Q6K { raw, .. }
            | PackJob::Bytes { raw, .. } => raw.len(),
            PackJob::EmptyBytes { .. } => 0,
        }
    }
}

fn flush_pack_jobs(
    pending: &mut Vec<PackJob>,
    pending_bytes: &mut usize,
    out: &mut impl Write,
    total_written: &mut u64,
    per_tensor_written: &mut [u64],
    allow_sign: bool,
    nthreads: usize,
) {
    if pending.is_empty() { return; }
    let n = pending.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(pending[i].raw_len()));
    let mut encs: Vec<Vec<u8>> = vec![Vec::new(); n];
    let enc_ptr = encs.as_mut_ptr() as usize;
    let jobs_ref: &[PackJob] = pending;
    let order_ref: &[usize] = &order;
    let workers = nthreads.min(n);
    let sub_th = (nthreads / workers).max(1);
    let next = AtomicUsize::new(0);

    std::thread::scope(|sc| for _ in 0..workers {
        sc.spawn(|| loop {
            let oi = next.fetch_add(1, Ordering::Relaxed);
            if oi >= n { break; }
            let ji = order_ref[oi];
            let enc = match &jobs_ref[ji] {
                PackJob::Ternary { kind, ne0, srows, sbytes, is_last, raw, .. } => {
                    if let Some((scales, wbuf)) = unpack_ternary(*kind, *ne0, *srows, &raw[..*sbytes]) {
                        let tail = if *is_last { &raw[*sbytes..] } else { &[][..] };
                        let cand = encode_ternary_band(*kind, *ne0, *srows, &scales, &wbuf, tail, allow_sign, sub_th);
                        if cand.len() >= 1 + raw.len() {
                            let mut r = Vec::with_capacity(1 + raw.len());
                            r.push(2u8);
                            r.extend_from_slice(raw);
                            r
                        } else {
                            cand
                        }
                    } else {
                        let mut r = Vec::with_capacity(1 + raw.len());
                        r.push(2u8);
                        r.extend_from_slice(raw);
                        r
                    }
                }
                PackJob::U16 { pb, raw, .. } => encode_u16_chunk(raw, *pb),
                PackJob::F32 { pb, raw, .. } => encode_f32_chunk(raw, *pb),
                PackJob::Q4K { pb, raw, .. } => encode_q4k_chunk(raw, *pb),
                PackJob::Q6K { pb, raw, .. } => encode_q6k_chunk(raw, *pb),
                PackJob::Bytes { raw, .. } => encode_plane(raw),
                PackJob::EmptyBytes { .. } => vec![0u8],
            };
            unsafe { *(enc_ptr as *mut Vec<u8>).add(ji) = enc; }
        });
    });

    for (job, enc) in pending.iter().zip(encs.iter()) {
        out.write_all(&(enc.len() as u64).to_le_bytes()).expect("write chunk len");
        out.write_all(enc).expect("write chunk payload");
        let w = 8 + enc.len() as u64;
        *total_written += w;
        per_tensor_written[job.ti()] += w;
    }
    pending.clear();
    *pending_bytes = 0;
}

fn pack(input: &str, output: &str, allow_sign: bool) {
    let nthreads = threads();
    let (total_len, src_hash) = hash_file_streaming(input, nthreads);
    assert!(total_len <= (1u64 << 38), "input exceeds TERNZ4 256 GiB bound");
    let (hdr_bytes, meta) = read_container_header_from_file(input, total_len);
    let header_end = meta.header_end;
    assert!(header_end <= (1u64 << 28), "header exceeds 256 MiB bound");
    let header_comp = encode_header_parallel(&hdr_bytes, nthreads);

    let mut inp = File::open(input).expect("open input");
    let mut out = BufWriter::with_capacity(4 << 20, File::create(output).expect("create output"));
    let flags = match meta.kind { Container::Gguf => FLAG_GGUF, Container::Safetensors => FLAG_SAFETENSORS };
    out.write_all(MAGIC).expect("write magic");
    out.write_all(&flags.to_le_bytes()).expect("write flags");
    out.write_all(&total_len.to_le_bytes()).expect("write total_len");
    out.write_all(&src_hash.to_le_bytes()).expect("write hash");
    out.write_all(&header_end.to_le_bytes()).expect("write header_end");
    out.write_all(&(header_comp.len() as u64).to_le_bytes()).expect("write hlen");
    out.write_all(&header_comp).expect("write header");

    let mut total_written = 48u64 + header_comp.len() as u64;
    let mut per_tensor_written = vec![0u64; meta.tensors.len()];
    let mut pending: Vec<PackJob> = Vec::new();
    let mut pending_bytes = 0usize;
    const PACK_QUEUE_MAX_JOBS: usize = 24;
    const PACK_QUEUE_MAX_BYTES: usize = 24 << 20;

    for (ti, t) in meta.tensors.iter().enumerate() {
        let pl = plan(t, meta.align);
        match pl {
            Plan::F16Matrix(ne0, rows, pb) => {
                flush_pack_jobs(&mut pending, &mut pending_bytes, &mut out, &mut total_written, &mut per_tensor_written, allow_sign, nthreads);
                let w = encode_f16_matrix_streaming(&mut inp, t, ne0, rows, pb, &mut out, nthreads) as u64;
                total_written += w;
                per_tensor_written[ti] += w;
            }
            Plan::Ternary(kind, ne0, rows, pb) => {
                let nbands = (rows + TERN_BAND_ROWS - 1) / TERN_BAND_ROWS;
                let gw = kind.group_weights();
                let bb = kind.block_bytes();
                let tail_len = (t.size - pb) as usize;
                inp.seek(SeekFrom::Start(t.start)).expect("seek ternary");
                for bi in 0..nbands {
                    let r0 = bi * TERN_BAND_ROWS;
                    let srows = (rows - r0).min(TERN_BAND_ROWS);
                    let sbytes = (srows * ne0 / gw) * bb;
                    let is_last = bi + 1 == nbands;
                    let read_len = sbytes + if is_last { tail_len } else { 0 };
                    if pending.len() >= PACK_QUEUE_MAX_JOBS || (!pending.is_empty() && pending_bytes + read_len > PACK_QUEUE_MAX_BYTES) {
                        flush_pack_jobs(&mut pending, &mut pending_bytes, &mut out, &mut total_written, &mut per_tensor_written, allow_sign, nthreads);
                    }
                    let mut raw = vec![0u8; read_len];
                    inp.read_exact(&mut raw).expect("read ternary band");
                    pending_bytes += read_len;
                    pending.push(PackJob::Ternary { ti, kind, ne0, srows, sbytes, is_last, raw });
                }
            }
            Plan::U16Seq(pb) | Plan::F32Seq(pb) | Plan::Q4K(pb) | Plan::Q6K(pb) => {
                let stride = generic_band_stride(pl) as u64;
                let mut off = 0u64;
                inp.seek(SeekFrom::Start(t.start)).expect("seek generic");
                while off < t.size {
                    let is_last = off + stride >= t.size;
                    let chunk_len = if is_last { (t.size - off) as usize } else { stride as usize };
                    let chunk_pb = if off < pb { (pb - off).min(chunk_len as u64) as usize } else { 0 };
                    if pending.len() >= PACK_QUEUE_MAX_JOBS || (!pending.is_empty() && pending_bytes + chunk_len > PACK_QUEUE_MAX_BYTES) {
                        flush_pack_jobs(&mut pending, &mut pending_bytes, &mut out, &mut total_written, &mut per_tensor_written, allow_sign, nthreads);
                    }
                    let mut raw = vec![0u8; chunk_len];
                    inp.read_exact(&mut raw).expect("read generic chunk");
                    pending_bytes += chunk_len;
                    let job = match pl {
                        Plan::U16Seq(_) => PackJob::U16 { ti, pb: chunk_pb, raw },
                        Plan::F32Seq(_) => PackJob::F32 { ti, pb: chunk_pb, raw },
                        Plan::Q4K(_) => PackJob::Q4K { ti, pb: chunk_pb, raw },
                        Plan::Q6K(_) => PackJob::Q6K { ti, pb: chunk_pb, raw },
                        _ => unreachable!(),
                    };
                    pending.push(job);
                    off += chunk_len as u64;
                }
            }
            Plan::Bytes => {
                let stride = GENERIC_BAND_BYTES as u64;
                inp.seek(SeekFrom::Start(t.start)).expect("seek bytes");
                if t.size == 0 {
                    if pending.len() >= PACK_QUEUE_MAX_JOBS {
                        flush_pack_jobs(&mut pending, &mut pending_bytes, &mut out, &mut total_written, &mut per_tensor_written, allow_sign, nthreads);
                    }
                    pending.push(PackJob::EmptyBytes { ti });
                } else {
                    let mut off = 0u64;
                    while off < t.size {
                        let chunk_len = (t.size - off).min(stride) as usize;
                        if pending.len() >= PACK_QUEUE_MAX_JOBS || (!pending.is_empty() && pending_bytes + chunk_len > PACK_QUEUE_MAX_BYTES) {
                            flush_pack_jobs(&mut pending, &mut pending_bytes, &mut out, &mut total_written, &mut per_tensor_written, allow_sign, nthreads);
                        }
                        let mut raw = vec![0u8; chunk_len];
                        inp.read_exact(&mut raw).expect("read bytes chunk");
                        pending_bytes += chunk_len;
                        pending.push(PackJob::Bytes { ti, raw });
                        off += chunk_len as u64;
                    }
                }
            }
        }
    }
    flush_pack_jobs(&mut pending, &mut pending_bytes, &mut out, &mut total_written, &mut per_tensor_written, allow_sign, nthreads);
    out.flush().expect("flush output");

    let mut by_kind: std::collections::BTreeMap<&str, (u64, u64)> = Default::default();
    by_kind.insert("header", (header_end, header_comp.len() as u64));
    let verbose = env_flag_on("TERNZ_VERBOSE");
    for (ti, t) in meta.tensors.iter().enumerate() {
        let w = per_tensor_written[ti];
        let k = match plan(t, meta.align) {
            Plan::Ternary(..) => "ternary",
            Plan::F16Matrix(..) | Plan::U16Seq(_) => "f16/bf16",
            _ => "other",
        };
        let e = by_kind.entry(k).or_insert((0, 0));
        e.0 += t.size;
        e.1 += w;
        if verbose {
            eprintln!("{:40} {:?} type {} {} -> {}", t.name, t.dims, t.ty, t.size, w);
        }
    }
    for (k, (a, b)) in &by_kind {
        let pct = if *a == 0 { 100.0 } else { 100.0 * *b as f64 / *a as f64 };
        eprintln!("{:8} {:>12} -> {:>12} bytes ({:.2}%)", k, a, b, pct);
    }
    eprintln!(
        "total    {:>12} -> {:>12} bytes ({:.2}% smaller)",
        total_len,
        total_written,
        100.0 * (1.0 - total_written as f64 / total_len as f64)
    );
}

fn unpack_stream(inp: &mut impl Read, out: &mut impl Write, nthreads: usize) -> Result<(), String> {
    let mut magic = [0u8; 8];
    inp.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
    assert!(&magic == MAGIC, "not a TERNZ4 archive");
    let flags = read_u64_le(inp);
    let total_len = read_u64_le(inp);
    let want_hash = read_u64_le(inp);
    let hdr_u64 = read_u64_le(inp);
    let hlen_u64 = read_u64_le(inp);
    assert!(flags <= 1, "unsupported TERNZ4 container flags");
    assert!(total_len <= (1u64 << 38) && hdr_u64 <= (1u64 << 28) && hdr_u64 <= total_len, "corrupt TERNZ4 bounds");
    let hdr_end = usize::try_from(hdr_u64).expect("hdr_end overflow");
    let hlen = usize::try_from(hlen_u64).expect("hlen overflow");
    assert!(hlen <= hdr_end + (16 << 20), "corrupt TERNZ4 header comp len");

    let mut hdr_comp = vec![0u8; hlen];
    inp.read_exact(&mut hdr_comp).expect("truncated TERNZ4 header stream");
    let hdr = decode_header_parallel(&hdr_comp, hdr_end, nthreads);
    drop(hdr_comp);

    let meta = if flags == FLAG_GGUF {
        parse_gguf_header(&hdr, total_len)
    } else {
        parse_safetensors_header(&hdr, total_len)
    };
    assert!(meta.header_end == hdr_u64, "header_end mismatch");

    let mut hasher = StreamingHash64::new();
    hasher.update(&hdr, nthreads);
    out.write_all(&hdr).expect("write decoded header");
    drop(hdr);

    let prof = env_flag_on("TERNZ_PROFILE");
    let t_start = std::time::Instant::now();
    let mut t_f16 = std::time::Duration::ZERO;
    let mut t_tern = std::time::Duration::ZERO;
    let mut t_tern_k0 = std::time::Duration::ZERO;
    let mut t_tern_kgt0 = std::time::Duration::ZERO;
    let mut n_k0 = 0usize;
    let mut n_kgt0 = 0usize;
    let mut t_other = std::time::Duration::ZERO;

    let mut at = hdr_u64;
    for t in &meta.tensors {
        assert!(t.start == at, "non-contiguous tensor tiling");
        let pl = plan(t, meta.align);
        let tt0 = if prof { Some(std::time::Instant::now()) } else { None };
        match pl {
            Plan::F16Matrix(ne0, rows, pb) => {
                decode_f16_matrix_streaming(inp, t, ne0, rows, pb, out, &mut hasher, nthreads);
                if let Some(s) = tt0 { t_f16 += s.elapsed(); }
            }
            Plan::Ternary(kind, ne0, rows, pb) => {
                let nbands = (rows + TERN_BAND_ROWS - 1) / TERN_BAND_ROWS;
                let gw = kind.group_weights();
                let bb = kind.block_bytes();
                let tail_len = (t.size - pb) as usize;
                for bi in 0..nbands {
                    let r0 = bi * TERN_BAND_ROWS;
                    let srows = (rows - r0).min(TERN_BAND_ROWS);
                    let sbytes = (srows * ne0 / gw) * bb;
                    let is_last = bi + 1 == nbands;
                    let tlen = if is_last { tail_len } else { 0 };
                    let blen = usize::try_from(read_u64_le(inp)).expect("tern band len overflow");
                    assert!(blen >= 1 && blen <= sbytes + tlen + (8 << 20), "corrupt tern band len");
                    let mut comp = vec![0u8; blen];
                    inp.read_exact(&mut comp).expect("truncated tern band");
                    let mut bdst = vec![0u8; sbytes];
                    let mut tdst = vec![0u8; tlen];
                    let tb0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let k_band = if comp.len() >= 3 && comp[0] == 0 { comp[2] } else { 0 };
                    decode_ternary_band(kind, ne0, srows, &comp, &mut bdst, &mut tdst, nthreads);
                    if let Some(s) = tb0 {
                        let dt = s.elapsed();
                        if k_band == 0 { n_k0 += 1; t_tern_k0 += dt; } else { n_kgt0 += 1; t_tern_kgt0 += dt; }
                    }
                    hasher.update(&bdst, nthreads);
                    out.write_all(&bdst).expect("write tern band");
                    if tlen > 0 {
                        hasher.update(&tdst, nthreads);
                        out.write_all(&tdst).expect("write tern tail");
                    }
                }
                if let Some(s) = tt0 { t_tern += s.elapsed(); }
            }
            Plan::U16Seq(pb) | Plan::F32Seq(pb) | Plan::Q4K(pb) | Plan::Q6K(pb) => {
                let stride = generic_band_stride(pl) as u64;
                let mut off = 0u64;
                while off < t.size {
                    let is_last = off + stride >= t.size;
                    let chunk_len = if is_last { (t.size - off) as usize } else { stride as usize };
                    let chunk_pb = if off < pb { (pb - off).min(chunk_len as u64) as usize } else { 0 };
                    let clen = usize::try_from(read_u64_le(inp)).expect("generic chunk len overflow");
                    assert!(clen >= 1 && clen <= chunk_len + (4 << 20), "corrupt generic chunk len");
                    let mut comp = vec![0u8; clen];
                    inp.read_exact(&mut comp).expect("truncated generic chunk");
                    let mut dst = vec![0u8; chunk_len];
                    match pl {
                        Plan::U16Seq(_) => decode_u16_chunk(&comp, chunk_pb, &mut dst),
                        Plan::F32Seq(_) => decode_f32_chunk(&comp, chunk_pb, &mut dst),
                        Plan::Q4K(_) => decode_q4k_chunk(&comp, chunk_pb, &mut dst),
                        Plan::Q6K(_) => decode_q6k_chunk(&comp, chunk_pb, &mut dst),
                        _ => unreachable!(),
                    }
                    hasher.update(&dst, nthreads);
                    out.write_all(&dst).expect("write generic chunk");
                    off += chunk_len as u64;
                }
                if let Some(s) = tt0 { t_other += s.elapsed(); }
            }
            Plan::Bytes => {
                let stride = GENERIC_BAND_BYTES as u64;
                if t.size == 0 {
                    let clen = usize::try_from(read_u64_le(inp)).expect("empty bytes len");
                    assert!(clen == 1, "corrupt empty bytes stream");
                    let mut b = [0u8; 1];
                    inp.read_exact(&mut b).expect("truncated empty bytes");
                    assert!(b[0] == 0, "corrupt empty bytes tag");
                } else {
                    let mut off = 0u64;
                    while off < t.size {
                        let chunk_len = (t.size - off).min(stride) as usize;
                        let clen = usize::try_from(read_u64_le(inp)).expect("bytes chunk len");
                        assert!(clen >= 1 && clen <= chunk_len + (4 << 20), "corrupt bytes chunk len");
                        let mut comp = vec![0u8; clen];
                        inp.read_exact(&mut comp).expect("truncated bytes chunk");
                        let mut dst = vec![0u8; chunk_len];
                        decode_plane(&comp, &mut dst);
                        hasher.update(&dst, nthreads);
                        out.write_all(&dst).expect("write bytes chunk");
                        off += chunk_len as u64;
                    }
                }
                if let Some(s) = tt0 { t_other += s.elapsed(); }
            }
        }
        at += t.size;
    }
    if prof {
        eprintln!(
            "[profile] total={:.3}s f16={:.3}s ternary={:.3}s (k0:{}={:.3}s, k>0:{}={:.3}s) other={:.3}s",
            t_start.elapsed().as_secs_f64(),
            t_f16.as_secs_f64(),
            t_tern.as_secs_f64(),
            n_k0, t_tern_k0.as_secs_f64(),
            n_kgt0, t_tern_kgt0.as_secs_f64(),
            t_other.as_secs_f64()
        );
    }
    assert!(at == total_len, "incomplete tensor tiling");
    let mut extra = [0u8; 1];
    assert!(inp.read(&mut extra).expect("check eof") == 0, "trailing bytes in TERNZ4 archive");
    out.flush().expect("flush output");

    let got_hash = hasher.finish();
    if got_hash != want_hash {
        return Err(format!("checksum mismatch: got {:016x}, expected {:016x}", got_hash, want_hash));
    }
    Ok(())
}

struct UnlinkOnDrop(Option<String>);
impl Drop for UnlinkOnDrop {
    fn drop(&mut self) {
        if let Some(ref p) = self.0 {
            let _ = fs::remove_file(p);
        }
    }
}

fn unpack(input: &str, output: &str) {
    let nthreads = threads();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader: Box<dyn Read> = if input == "-" {
        Box::new(BufReader::with_capacity(4 << 20, stdin.lock()))
    } else {
        Box::new(BufReader::with_capacity(4 << 20, File::open(input).expect("open input")))
    };
    let mut writer: Box<dyn Write> = if output == "-" {
        Box::new(BufWriter::with_capacity(4 << 20, stdout.lock()))
    } else {
        Box::new(BufWriter::with_capacity(4 << 20, File::create(output).expect("create output")))
    };
    // Arm cleanup guard only after both input and output open succeed.
    let mut guard = UnlinkOnDrop(if output == "-" { None } else { Some(output.to_string()) });
    if let Err(msg) = unpack_stream(&mut reader, &mut writer, nthreads) {
        panic!("ternz unpack failed: {}", msg);
    }
    guard.0 = None;
}

const USAGE: &str = "usage:\n  ternz pack   [--sign] <in.gguf|in.safetensors> <out.tz>\n  ternz unpack <in.tz|->                         <out.gguf|out.safetensors|->";

fn usage() -> ! {
    eprintln!("{}", USAGE);
    std::process::exit(2);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match (a.get(1).map(|s| s.as_str()), a.len()) {
        (Some("-h" | "--help" | "help"), 2) => {
            eprintln!("{}", USAGE);
        }
        (Some("pack"), 4) if !a[2].starts_with('-') && !a[3].starts_with('-') => pack(&a[2], &a[3], false),
        (Some("pack"), 5) if a[2] == "--sign" && !a[3].starts_with('-') && !a[4].starts_with('-') => pack(&a[3], &a[4], true),
        (Some("unpack"), 4) if (a[2] == "-" || !a[2].starts_with('-')) && (a[3] == "-" || !a[3].starts_with('-')) => unpack(&a[2], &a[3]),
        _ => usage(),
    }
}
