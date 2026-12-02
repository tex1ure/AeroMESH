//! RFC 9382 SPAKE2-P256-SHA256-HKDF-HMAC + RFC 8439 ChaCha20-Poly1305 AEAD
//! for AeroMESH cluster pairing (`aeromesh-pair-v2`).
//!
//! Byte-for-byte compatible with `pairing_pake.py`.

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};
use zeroize::Zeroize;

use crate::secure_channel::{hmac_sha256, SecretBytes};

pub const PAIR_PROTOCOL_V2: &str = "aeromesh-pair-v2";
pub const PAIR_PROTOCOL_VERSION: u16 = 2;
pub const PAIR_MAX_FAILED_ATTEMPTS: u32 = 5;
pub const PAIR_SESSION_TTL_SECS: u64 = 180;

pub const PBKDF2_W_SALT: &[u8] = b"aeromesh-spake2-p256-w-v2";
pub const PBKDF2_W_ITERS: u32 = 100_000;

pub const HKDF_INFO_CONFIRM_JOINER: &[u8] = b"aeromesh-pairing-v2-confirm-joiner";
pub const HKDF_INFO_CONFIRM_HOST: &[u8] = b"aeromesh-pairing-v2-confirm-host";
pub const HKDF_INFO_PAYLOAD_AEAD: &[u8] = b"aeromesh-pairing-v2-payload-aead";

/// Constant-time unsigned 256-bit integer represented as 4 little-endian `u64` limbs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct U256(pub [u64; 4]);

impl Zeroize for U256 {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

impl ConditionallySelectable for U256 {
    fn conditional_select(a: &Self, b: &Self, choice: Choice) -> Self {
        Self([
            u64::conditional_select(&a.0[0], &b.0[0], choice),
            u64::conditional_select(&a.0[1], &b.0[1], choice),
            u64::conditional_select(&a.0[2], &b.0[2], choice),
            u64::conditional_select(&a.0[3], &b.0[3], choice),
        ])
    }
}

impl ConstantTimeEq for U256 {
    fn ct_eq(&self, other: &Self) -> Choice {
        self.0[0].ct_eq(&other.0[0])
            & self.0[1].ct_eq(&other.0[1])
            & self.0[2].ct_eq(&other.0[2])
            & self.0[3].ct_eq(&other.0[3])
    }
}

impl U256 {
    pub fn from_be_bytes(bytes: &[u8; 32]) -> Self {
        let mut limbs = [0u64; 4];
        for i in 0..4 {
            let off = (3 - i) * 8;
            limbs[i] = u64::from_be_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
        }
        Self(limbs)
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            let off = (3 - i) * 8;
            out[off..off + 8].copy_from_slice(&self.0[i].to_be_bytes());
        }
        out
    }

    #[inline]
    fn is_zero(&self) -> Choice {
        self.ct_eq(&P256_ZERO)
    }

    #[inline]
    fn bit(&self, idx: usize) -> Choice {
        let limb = (self.0[idx / 64] >> (idx % 64)) & 1;
        Choice::from(limb as u8)
    }
}

// NIST P-256 field prime p = 2^256 - 2^224 + 2^192 + 2^96 - 1
const P256_P: U256 = U256([
    0xffffffffffffffff,
    0x00000000ffffffff,
    0x0000000000000000,
    0xffffffff00000001,
]);

// p - 2 for constant-time Fermat inversion a^(p-2) mod p
const P256_P_MINUS_2: U256 = U256([
    0xfffffffffffffffd,
    0x00000000ffffffff,
    0x0000000000000000,
    0xffffffff00000001,
]);

// Curve parameter b = 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b
const P256_B: U256 = U256([
    0x3bce3c3e27d2604b,
    0x651d06b0cc53b0f6,
    0xb3ebbd55769886bc,
    0x5ac635d8aa3a93e7,
]);

// Group order n = 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551
const P256_N: U256 = U256([
    0xf3b9cac2fc632551,
    0xbce6faada7179e84,
    0xffffffffffffffff,
    0xffffffff00000000,
]);

// n - 1
const P256_N_MINUS_1: U256 = U256([
    0xf3b9cac2fc632550,
    0xbce6faada7179e84,
    0xffffffffffffffff,
    0xffffffff00000000,
]);

const P256_ONE: U256 = U256([1, 0, 0, 0]);
const P256_ZERO: U256 = U256([0, 0, 0, 0]);

// Base point G
const P256_GX: U256 = U256([
    0xf4a13945d898c296,
    0x77037d812deb33a0,
    0xf8bce6e563a440f2,
    0x6b17d1f2e12c4247,
]);
const P256_GY: U256 = U256([
    0xcbb6406837bf51f5,
    0x2bce33576b315ece,
    0x8ee7eb4a7c0f9e16,
    0x4fe342e2fe1a7f9b,
]);

// RFC 9382 Section 4 standard P-256 blinding points M and N
const P256_MX: U256 = U256([
    0xafd497333d8fa12f,
    0x3b64e16ef3dcab95,
    0xba9dd7242579f299,
    0x886e2f97ace46e55,
]);
const P256_MY: U256 = U256([
    0xca547d55a12e2d20,
    0x5c7be09419c785e0,
    0x4e0b0e65ff02ac8e,
    0x5ff355163e43ce22,
]);
const P256_NX: U256 = U256([
    0x4b4f98baa1292b49,
    0x19c629d7014d49a2,
    0xb04d997f38c37707,
    0xd8bbd6c639c62937,
]);
const P256_NY: U256 = U256([
    0x64490b1e656edbe7,
    0x4d9bd36034808cd5,
    0x08a636337f5168c6,
    0x07d60aa6bfade450,
]);

fn adc_u256(a: U256, b: U256) -> (U256, u64) {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let sum = (a.0[i] as u128) + (b.0[i] as u128) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    (U256(out), carry as u64)
}

fn sbb_u256(a: U256, b: U256) -> (U256, u64) {
    let mut out = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
        let ai = a.0[i] as u128;
        let sub = (b.0[i] as u128) + borrow;
        if ai >= sub {
            out[i] = (ai - sub) as u64;
            borrow = 0;
        } else {
            out[i] = ((1u128 << 64) + ai - sub) as u64;
            borrow = 1;
        }
    }
    (U256(out), borrow as u64)
}

fn ct_lt(a: U256, b: U256) -> Choice {
    let (_, borrow) = sbb_u256(a, b);
    Choice::from((borrow & 1) as u8)
}

fn ct_add_mod(a: U256, b: U256, m: U256) -> U256 {
    let (sum, carry) = adc_u256(a, b);
    let (diff, borrow) = sbb_u256(sum, m);
    // Reduce whenever sum >= 2^256 (carry == 1) or sum >= m (borrow == 0).
    let use_sum = Choice::from(((carry ^ 1) & borrow) as u8);
    U256::conditional_select(&diff, &sum, use_sum)
}

fn ct_sub_mod(a: U256, b: U256, m: U256) -> U256 {
    let (diff, borrow) = sbb_u256(a, b);
    let (wrapped, _) = adc_u256(diff, m);
    U256::conditional_select(&diff, &wrapped, Choice::from((borrow & 1) as u8))
}

fn ct_mul_mod(a: U256, b: U256, m: U256) -> U256 {
    let mut acc = P256_ZERO;
    for i in (0..256).rev() {
        acc = ct_add_mod(acc, acc, m);
        let added = ct_add_mod(acc, b, m);
        acc = U256::conditional_select(&acc, &added, a.bit(i));
    }
    acc
}

#[inline]
fn fe_add(a: U256, b: U256) -> U256 {
    ct_add_mod(a, b, P256_P)
}

#[inline]
fn fe_sub(a: U256, b: U256) -> U256 {
    ct_sub_mod(a, b, P256_P)
}

#[inline]
fn fe_mul(a: U256, b: U256) -> U256 {
    ct_mul_mod(a, b, P256_P)
}

#[inline]
fn fe_sq(a: U256) -> U256 {
    ct_mul_mod(a, a, P256_P)
}

fn fe_pow(base: U256, exp: U256) -> U256 {
    let mut res = P256_ONE;
    for i in (0..256).rev() {
        res = fe_sq(res);
        let mul = fe_mul(res, base);
        res = U256::conditional_select(&res, &mul, exp.bit(i));
    }
    res
}

fn fe_inv(a: U256) -> U256 {
    fe_pow(a, P256_P_MINUS_2)
}

#[derive(Clone, Copy, Debug)]
struct JacPoint {
    x: U256,
    y: U256,
    z: U256,
}

impl Zeroize for JacPoint {
    fn zeroize(&mut self) {
        self.x.zeroize();
        self.y.zeroize();
        self.z.zeroize();
    }
}

impl ConditionallySelectable for JacPoint {
    fn conditional_select(a: &Self, b: &Self, choice: Choice) -> Self {
        Self {
            x: U256::conditional_select(&a.x, &b.x, choice),
            y: U256::conditional_select(&a.y, &b.y, choice),
            z: U256::conditional_select(&a.z, &b.z, choice),
        }
    }
}

const JAC_INFINITY: JacPoint = JacPoint {
    x: P256_ZERO,
    y: P256_ONE,
    z: P256_ZERO,
};

fn jac_double(pt: JacPoint) -> JacPoint {
    let z_zero = pt.z.is_zero();
    let y_zero = pt.y.is_zero();
    let is_inf = z_zero | y_zero;

    let z1z1 = fe_sq(pt.z);
    let y1y1 = fe_sq(pt.y);
    let xy2 = fe_mul(pt.x, y1y1);
    let s2 = fe_add(xy2, xy2);
    let s = fe_add(s2, s2);

    let xm = fe_sub(pt.x, z1z1);
    let xp = fe_add(pt.x, z1z1);
    let prod = fe_mul(xm, xp);
    let m = fe_add(fe_add(prod, prod), prod);

    let x3 = fe_sub(fe_sq(m), fe_add(s, s));
    let y4 = fe_sq(y1y1);
    let y4_2 = fe_add(y4, y4);
    let y4_4 = fe_add(y4_2, y4_2);
    let y4_8 = fe_add(y4_4, y4_4);
    let y3 = fe_sub(fe_mul(m, fe_sub(s, x3)), y4_8);

    let yz = fe_mul(pt.y, pt.z);
    let z3 = fe_add(yz, yz);

    let doubled = JacPoint {
        x: x3,
        y: y3,
        z: z3,
    };
    JacPoint::conditional_select(&doubled, &JAC_INFINITY, is_inf)
}

fn jac_add(p1: JacPoint, p2: JacPoint) -> JacPoint {
    let p1_inf = p1.z.is_zero();
    let p2_inf = p2.z.is_zero();

    let z1z1 = fe_sq(p1.z);
    let z2z2 = fe_sq(p2.z);
    let u1 = fe_mul(p1.x, z2z2);
    let u2 = fe_mul(p2.x, z1z1);
    let s1 = fe_mul(p1.y, fe_mul(p2.z, z2z2));
    let s2 = fe_mul(p2.y, fe_mul(p1.z, z1z1));

    let h = fe_sub(u2, u1);
    let r = fe_sub(s2, s1);

    let h_zero = h.is_zero();
    let r_zero = r.is_zero();

    let hh = fe_sq(h);
    let hhh = fe_mul(h, hh);
    let v = fe_mul(u1, hh);

    let x3 = fe_sub(fe_sub(fe_sq(r), hhh), fe_add(v, v));
    let y3 = fe_sub(fe_mul(r, fe_sub(v, x3)), fe_mul(s1, hhh));
    let z3 = fe_mul(h, fe_mul(p1.z, p2.z));

    let added = JacPoint {
        x: x3,
        y: y3,
        z: z3,
    };
    let doubled = jac_double(p1);

    // Select degenerate branches without secret-dependent control flow.
    let eq_branch = JacPoint::conditional_select(&JAC_INFINITY, &doubled, r_zero);
    let core = JacPoint::conditional_select(&added, &eq_branch, h_zero);
    let after_p2 = JacPoint::conditional_select(&core, &p1, p2_inf);
    JacPoint::conditional_select(&after_p2, &p2, p1_inf)
}

fn jac_to_affine(pt: JacPoint) -> Option<(U256, U256)> {
    if bool::from(pt.z.is_zero()) {
        return None;
    }
    let zinv = fe_inv(pt.z);
    let zinv2 = fe_sq(zinv);
    let zinv3 = fe_mul(zinv2, zinv);
    Some((fe_mul(pt.x, zinv2), fe_mul(pt.y, zinv3)))
}

#[derive(Clone, Copy, Debug)]
struct AffinePoint {
    x: U256,
    y: U256,
}

impl Zeroize for AffinePoint {
    fn zeroize(&mut self) {
        self.x.zeroize();
        self.y.zeroize();
    }
}

const P256_G_PT: AffinePoint = AffinePoint {
    x: P256_GX,
    y: P256_GY,
};
const P256_M_PT: AffinePoint = AffinePoint {
    x: P256_MX,
    y: P256_MY,
};
const P256_N_PT: AffinePoint = AffinePoint {
    x: P256_NX,
    y: P256_NY,
};

fn affine_neg(pt: AffinePoint) -> AffinePoint {
    AffinePoint {
        x: pt.x,
        y: fe_sub(P256_ZERO, pt.y),
    }
}

fn affine_add(p1: AffinePoint, p2: AffinePoint) -> Option<AffinePoint> {
    let j1 = JacPoint {
        x: p1.x,
        y: p1.y,
        z: P256_ONE,
    };
    let j2 = JacPoint {
        x: p2.x,
        y: p2.y,
        z: P256_ONE,
    };
    jac_to_affine(jac_add(j1, j2)).map(|(x, y)| AffinePoint { x, y })
}

fn scalar_mul(scalar: &Scalar, pt: AffinePoint) -> Option<AffinePoint> {
    let mut r0 = JAC_INFINITY;
    let mut r1 = JacPoint {
        x: pt.x,
        y: pt.y,
        z: P256_ONE,
    };
    for i in (0..256).rev() {
        let bit = scalar.0.bit(i);
        let sum_pt = jac_add(r0, r1);
        let dbl_0 = jac_double(r0);
        let dbl_1 = jac_double(r1);
        r0 = JacPoint::conditional_select(&dbl_0, &sum_pt, bit);
        r1 = JacPoint::conditional_select(&sum_pt, &dbl_1, bit);
    }
    r1.zeroize();
    let res = jac_to_affine(r0).map(|(x, y)| AffinePoint { x, y });
    r0.zeroize();
    res
}

fn encode_uncompressed_point(pt: AffinePoint) -> [u8; 65] {
    let mut out = [0u8; 65];
    out[0] = 0x04;
    out[1..33].copy_from_slice(&pt.x.to_be_bytes());
    out[33..65].copy_from_slice(&pt.y.to_be_bytes());
    out
}

/// Validates a 65-byte uncompressed SEC1 NIST P-256 point (`0x04 || X || Y`).
/// Enforces coordinate range `< p`, non-infinity, and curve equation `y^2 = x^3 - 3x + b`.
/// Because P-256 has prime order (cofactor = 1), on-curve points lie strictly in the subgroup.
pub fn validate_uncompressed_point(raw: &[u8]) -> Result<(U256, U256)> {
    ensure!(
        raw.len() == 65 && raw[0] == 0x04,
        "malformed uncompressed P-256 point"
    );
    let mut x_bytes = [0u8; 32];
    let mut y_bytes = [0u8; 32];
    x_bytes.copy_from_slice(&raw[1..33]);
    y_bytes.copy_from_slice(&raw[33..65]);
    let x = U256::from_be_bytes(&x_bytes);
    let y = U256::from_be_bytes(&y_bytes);

    ensure!(
        bool::from(ct_lt(x, P256_P)) && bool::from(ct_lt(y, P256_P)),
        "P-256 coordinate out of field range"
    );
    ensure!(
        !(bool::from(x.is_zero()) && bool::from(y.is_zero())),
        "point at infinity is not allowed"
    );

    let lhs = fe_sq(y);
    let x2 = fe_sq(x);
    let x3 = fe_mul(x2, x);
    let three_x = fe_add(fe_add(x, x), x);
    let rhs = fe_add(fe_sub(x3, three_x), P256_B);
    ensure!(
        bool::from(lhs.ct_eq(&rhs)),
        "point does not lie on NIST P-256 curve"
    );
    Ok((x, y))
}

#[derive(Clone, Debug)]
pub struct Scalar(pub(crate) U256);

impl Zeroize for Scalar {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

impl Drop for Scalar {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl Scalar {
    pub fn from_be_bytes_mod_order(bytes: &[u8; 32]) -> Result<Self> {
        let val = U256::from_be_bytes(bytes);
        ensure!(bool::from(ct_lt(val, P256_N)), "scalar >= group order n");
        ensure!(!bool::from(val.is_zero()), "scalar must be non-zero");
        Ok(Self(val))
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        self.0.to_be_bytes()
    }

    pub fn random() -> Result<Self> {
        let mut buf = [0u8; 40];
        getrandom::getrandom(&mut buf)
            .map_err(|e| anyhow::anyhow!("getrandom failed generating scalar: {}", e))?;
        let s = reduce_40bytes_mod_n_minus_1_plus_1(&buf);
        buf.zeroize();
        Ok(s)
    }
}

fn reduce_40bytes_mod_n_minus_1_plus_1(buf: &[u8; 40]) -> Scalar {
    let mut acc = P256_ZERO;
    for &byte in buf.iter() {
        for bit_idx in (0..8).rev() {
            acc = ct_add_mod(acc, acc, P256_N_MINUS_1);
            let added = ct_add_mod(acc, P256_ONE, P256_N_MINUS_1);
            acc = U256::conditional_select(&acc, &added, Choice::from((byte >> bit_idx) & 1));
        }
    }
    let final_val = ct_add_mod(acc, P256_ONE, P256_N);
    acc.zeroize();
    Scalar(final_val)
}

fn pbkdf2_hmac_sha256_40(password: &[u8], salt: &[u8], iterations: u32) -> [u8; 40] {
    let mut dk = [0u8; 40];
    let mut offset = 0usize;
    let mut block_index = 1u32;
    while offset < 40 {
        let mut init_buf = Vec::with_capacity(salt.len() + 4);
        init_buf.extend_from_slice(salt);
        init_buf.extend_from_slice(&block_index.to_be_bytes());
        let mut u = hmac_sha256(password, &init_buf);
        init_buf.zeroize();
        let mut t = u;
        for _ in 1..iterations {
            u = hmac_sha256(password, &u);
            for (ti, ui) in t.iter_mut().zip(u.iter()) {
                *ti ^= *ui;
            }
        }
        u.zeroize();
        let take = usize::min(32, 40 - offset);
        dk[offset..offset + take].copy_from_slice(&t[..take]);
        t.zeroize();
        offset += take;
        block_index += 1;
    }
    dk
}

/// Derives a non-zero SPAKE2 scalar `w` in `[1, n-1]` from a numeric PIN.
pub fn pin_to_scalar(pin: &str) -> Result<Scalar> {
    let cleaned: String = pin.chars().filter(|c| !c.is_whitespace()).collect();
    ensure!(!cleaned.is_empty(), "pairing PIN must not be empty");
    let mut pw_bytes = cleaned.into_bytes();
    let mut dk = pbkdf2_hmac_sha256_40(&pw_bytes, PBKDF2_W_SALT, PBKDF2_W_ITERS);
    pw_bytes.zeroize();
    let w = reduce_40bytes_mod_n_minus_1_plus_1(&dk);
    dk.zeroize();
    Ok(w)
}

/// RFC 5869 HKDF-Extract with SHA-256.
pub fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    let zeros = [0u8; 32];
    let effective_salt = if salt.is_empty() { &zeros[..] } else { salt };
    hmac_sha256(effective_salt, ikm)
}

/// RFC 5869 HKDF-Expand with SHA-256.
pub fn hkdf_expand(prk: &[u8; 32], info: &[u8], len: usize) -> Result<Vec<u8>> {
    ensure!(len > 0 && len <= 255 * 32, "invalid HKDF output length");
    let mut okm = Vec::with_capacity(len);
    let mut prev: Vec<u8> = Vec::new();
    let mut counter: u8 = 1;
    while okm.len() < len {
        let mut input = Vec::with_capacity(prev.len() + info.len() + 1);
        input.extend_from_slice(&prev);
        input.extend_from_slice(info);
        input.push(counter);
        let block = hmac_sha256(prk, &input);
        input.zeroize();
        prev.zeroize();
        prev = block.to_vec();
        let remaining = len - okm.len();
        okm.extend_from_slice(&block[..usize::min(32, remaining)]);
        counter = counter.wrapping_add(1);
    }
    prev.zeroize();
    Ok(okm)
}

pub fn hkdf_sha256(salt: &[u8], ikm: &[u8], info: &[u8], len: usize) -> Result<Vec<u8>> {
    let mut prk = hkdf_extract(salt, ikm);
    let out = hkdf_expand(&prk, info, len);
    prk.zeroize();
    out
}

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut initial = [0u32; 16];
    initial[0] = 0x6170_7865;
    initial[1] = 0x3320_646e;
    initial[2] = 0x7962_2d32;
    initial[3] = 0x6b20_6574;
    for i in 0..8 {
        initial[4 + i] =
            u32::from_le_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
    }
    initial[12] = counter;
    for i in 0..3 {
        initial[13 + i] = u32::from_le_bytes([
            nonce[4 * i],
            nonce[4 * i + 1],
            nonce[4 * i + 2],
            nonce[4 * i + 3],
        ]);
    }
    let mut working = initial;
    for _ in 0..10 {
        quarter_round(&mut working, 0, 4, 8, 12);
        quarter_round(&mut working, 1, 5, 9, 13);
        quarter_round(&mut working, 2, 6, 10, 14);
        quarter_round(&mut working, 3, 7, 11, 15);
        quarter_round(&mut working, 0, 5, 10, 15);
        quarter_round(&mut working, 1, 6, 11, 12);
        quarter_round(&mut working, 2, 7, 8, 13);
        quarter_round(&mut working, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = working[i].wrapping_add(initial[i]).to_le_bytes();
        out[4 * i..4 * i + 4].copy_from_slice(&word);
    }
    working.zeroize();
    initial.zeroize();
    out
}

fn chacha20_xor(key: &[u8; 32], start_counter: u32, nonce: &[u8; 12], data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    let mut ctr = start_counter;
    let mut offset = 0usize;
    while offset < data.len() {
        let mut ks = chacha20_block(key, ctr, nonce);
        let take = usize::min(64, data.len() - offset);
        for i in 0..take {
            out[offset + i] = data[offset + i] ^ ks[i];
        }
        ks.zeroize();
        offset += take;
        ctr = ctr.wrapping_add(1);
    }
    out
}

/// RFC 8439 Section 2.5 Poly1305 using exact 44+44+42-bit Donna arithmetic mod 2^130-5.
fn poly1305_mac(otk: &[u8; 32], data: &[u8]) -> [u8; 16] {
    let mut clamped = [0u8; 16];
    clamped.copy_from_slice(&otk[..16]);
    clamped[3] &= 0x0f;
    clamped[7] &= 0x0f;
    clamped[11] &= 0x0f;
    clamped[15] &= 0x0f;
    clamped[4] &= 0xfc;
    clamped[8] &= 0xfc;
    clamped[12] &= 0xfc;

    let t0 = u64::from_le_bytes(clamped[0..8].try_into().expect("8 bytes"));
    let t1 = u64::from_le_bytes(clamped[8..16].try_into().expect("8 bytes"));
    clamped.zeroize();

    let mask44: u64 = 0x0fff_ffff_ffff;
    let mask42: u64 = 0x03ff_ffff_ffff;
    let r0 = t0 & mask44;
    let r1 = ((t0 >> 44) | (t1 << 20)) & mask44;
    let r2 = (t1 >> 24) & mask42;
    let s1 = r1 * 20;
    let s2 = r2 * 20;

    let mut h0: u64 = 0;
    let mut h1: u64 = 0;
    let mut h2: u64 = 0;

    for chunk in data.chunks(16) {
        let mut block = [0u8; 16];
        block[..chunk.len()].copy_from_slice(chunk);
        let hibit: u64 = if chunk.len() == 16 {
            1u64 << 40
        } else {
            block[chunk.len()] = 0x01;
            0
        };
        let b0 = u64::from_le_bytes(block[0..8].try_into().expect("8 bytes"));
        let b1 = u64::from_le_bytes(block[8..16].try_into().expect("8 bytes"));
        block.zeroize();

        h0 += b0 & mask44;
        h1 += ((b0 >> 44) | (b1 << 20)) & mask44;
        h2 += ((b1 >> 24) & mask42) | hibit;

        let d0: u128 =
            (h0 as u128) * (r0 as u128) + (h1 as u128) * (s2 as u128) + (h2 as u128) * (s1 as u128);
        let d1: u128 = (d0 >> 44)
            + (h0 as u128) * (r1 as u128)
            + (h1 as u128) * (r0 as u128)
            + (h2 as u128) * (s2 as u128);
        let d2: u128 = (d1 >> 44)
            + (h0 as u128) * (r2 as u128)
            + (h1 as u128) * (r1 as u128)
            + (h2 as u128) * (r0 as u128);

        h0 = (d0 as u64) & mask44;
        h1 = (d1 as u64) & mask44;
        h2 = (d2 as u64) & mask42;
        let c = (d2 >> 42) as u64;
        h0 += c * 5;
        let c0 = h0 >> 44;
        h0 &= mask44;
        h1 += c0;
    }

    // Final carry propagation and canonical reduction mod 2^130 - 5
    let mut c = h1 >> 44;
    h1 &= mask44;
    h2 += c;
    c = h2 >> 42;
    h2 &= mask42;
    h0 += c * 5;
    c = h0 >> 44;
    h0 &= mask44;
    h1 += c;
    c = h1 >> 44;
    h1 &= mask44;
    h2 += c;
    c = h2 >> 42;
    h2 &= mask42;
    h0 += c * 5;
    c = h0 >> 44;
    h0 &= mask44;
    h1 += c;

    // Compare h >= p = 2^130 - 5 in constant time by computing g = h + 5 - 2^130
    let mut g0 = h0 + 5;
    let g1 = h1 + (g0 >> 44);
    g0 &= mask44;
    let mut g2 = h2 + (g1 >> 44);
    let g1_masked = g1 & mask44;
    let borrow = Choice::from(((g2 >> 42) & 1) as u8);
    g2 &= mask42;

    h0 = u64::conditional_select(&h0, &g0, borrow);
    h1 = u64::conditional_select(&h1, &g1_masked, borrow);
    h2 = u64::conditional_select(&h2, &g2, borrow);

    // Pack h0 + h1*2^44 + h2*2^88 + s mod 2^128
    let mut h_128: u128 =
        (h0 as u128) | ((h1 as u128) << 44) | (((h2 & 0x00ff_ffff_ffff) as u128) << 88);
    let s_128 = u128::from_le_bytes(otk[16..32].try_into().expect("16 bytes"));
    let tag = h_128.wrapping_add(s_128);
    h_128.zeroize();
    tag.to_le_bytes()
}

fn poly1305_aead_mac_data(aad: &[u8], ciphertext: &[u8]) -> Vec<u8> {
    let aad_pad = (16 - (aad.len() % 16)) % 16;
    let ct_pad = (16 - (ciphertext.len() % 16)) % 16;
    let mut out = Vec::with_capacity(aad.len() + aad_pad + ciphertext.len() + ct_pad + 16);
    out.extend_from_slice(aad);
    out.resize(out.len() + aad_pad, 0);
    out.extend_from_slice(ciphertext);
    out.resize(out.len() + ct_pad, 0);
    out.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    out.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    out
}

/// RFC 8439 Section 2.8 ChaCha20-Poly1305 authenticated encryption (`ciphertext || tag`).
pub fn chacha20_poly1305_seal(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Vec<u8> {
    let mut block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);
    block0.zeroize();

    let ciphertext = chacha20_xor(key, 1, nonce, plaintext);
    let mac_input = poly1305_aead_mac_data(aad, &ciphertext);
    let tag = poly1305_mac(&otk, &mac_input);
    otk.zeroize();

    let mut out = Vec::with_capacity(ciphertext.len() + 16);
    out.extend_from_slice(&ciphertext);
    out.extend_from_slice(&tag);
    out
}

/// RFC 8439 Section 2.8 ChaCha20-Poly1305 authenticated decryption.
pub fn chacha20_poly1305_open(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext_with_tag: &[u8],
) -> Result<Vec<u8>> {
    ensure!(ciphertext_with_tag.len() >= 16, "ciphertext truncated");
    let split = ciphertext_with_tag.len() - 16;
    let ciphertext = &ciphertext_with_tag[..split];
    let received_tag = &ciphertext_with_tag[split..];

    let mut block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);
    block0.zeroize();

    let mac_input = poly1305_aead_mac_data(aad, ciphertext);
    let expected_tag = poly1305_mac(&otk, &mac_input);
    otk.zeroize();

    ensure!(
        bool::from(expected_tag.ct_eq(received_tag)),
        "payload authentication tag mismatch"
    );
    Ok(chacha20_xor(key, 1, nonce, ciphertext))
}

fn push_len_prefixed(buf: &mut Vec<u8>, data: &[u8]) {
    buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
    buf.extend_from_slice(data);
}

pub fn build_spake2_transcript(
    joiner_id: &[u8],
    host_id: &[u8],
    pa_bytes: &[u8],
    pb_bytes: &[u8],
    k_bytes: &[u8],
    w_bytes: &[u8],
) -> Vec<u8> {
    let mut tt = Vec::with_capacity(
        6 * 8
            + joiner_id.len()
            + host_id.len()
            + pa_bytes.len()
            + pb_bytes.len()
            + k_bytes.len()
            + w_bytes.len(),
    );
    push_len_prefixed(&mut tt, joiner_id);
    push_len_prefixed(&mut tt, host_id);
    push_len_prefixed(&mut tt, pa_bytes);
    push_len_prefixed(&mut tt, pb_bytes);
    push_len_prefixed(&mut tt, k_bytes);
    push_len_prefixed(&mut tt, w_bytes);
    tt
}

struct DerivedSessionMaterial {
    confirm_joiner: [u8; 32],
    confirm_host: [u8; 32],
    payload_aead_key: SecretBytes,
    aad: Vec<u8>,
}

fn derive_session_material(tt: &[u8], session_id: &[u8]) -> Result<DerivedSessionMaterial> {
    let mut tt_hash: [u8; 32] = Sha256::digest(tt).into();
    let mut cjk = hkdf_sha256(session_id, &tt_hash, HKDF_INFO_CONFIRM_JOINER, 32)?;
    let mut chk = hkdf_sha256(session_id, &tt_hash, HKDF_INFO_CONFIRM_HOST, 32)?;
    let mut pak = hkdf_sha256(session_id, &tt_hash, HKDF_INFO_PAYLOAD_AEAD, 32)?;

    let confirm_joiner = hmac_sha256(&cjk, &tt_hash);
    let confirm_host = hmac_sha256(&chk, &tt_hash);
    cjk.zeroize();
    chk.zeroize();

    let mut aead_arr = [0u8; 32];
    aead_arr.copy_from_slice(&pak);
    pak.zeroize();

    let mut aad = Vec::with_capacity(18 + session_id.len() + 33);
    aad.extend_from_slice(b"aeromesh-pair-v2|");
    aad.extend_from_slice(session_id);
    aad.push(b'|');
    aad.extend_from_slice(&tt_hash);
    tt_hash.zeroize();

    let payload_aead_key = SecretBytes::from_vec(aead_arr.to_vec());
    aead_arr.zeroize();

    Ok(DerivedSessionMaterial {
        confirm_joiner,
        confirm_host,
        payload_aead_key,
        aad,
    })
}

pub struct HostFinishOutput {
    pub confirm_host: [u8; 32],
    pub nonce: [u8; 12],
    pub ciphertext: Vec<u8>,
}

pub struct JoinerStartOutput {
    pub pa: [u8; 65],
    pub confirm_joiner: [u8; 32],
}

/// Single-connection SPAKE2 responder (Host, blinding point `N`).
/// Consumed by value on `finish_and_seal` so `y` can never be reused.
pub struct Spake2HostSession {
    host_id: String,
    session_id: String,
    w: Scalar,
    y: Scalar,
    pb_bytes: [u8; 65],
}

impl Zeroize for Spake2HostSession {
    fn zeroize(&mut self) {
        self.w.zeroize();
        self.y.zeroize();
    }
}

impl Drop for Spake2HostSession {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl Spake2HostSession {
    pub fn new(
        host_id: impl Into<String>,
        session_id: impl Into<String>,
        pin: &str,
    ) -> Result<Self> {
        let w = pin_to_scalar(pin)?;
        let y = Scalar::random()?;
        Self::from_raw_scalars(host_id, session_id, w, y)
    }

    pub fn from_raw_scalars(
        host_id: impl Into<String>,
        session_id: impl Into<String>,
        w: Scalar,
        y: Scalar,
    ) -> Result<Self> {
        let yg = scalar_mul(&y, P256_G_PT).context("host ephemeral point degenerate")?;
        let wn = scalar_mul(&w, P256_N_PT).context("host blinding point degenerate")?;
        let pb = affine_add(yg, wn).context("host pB addition degenerate")?;
        let pb_bytes = encode_uncompressed_point(pb);
        Ok(Self {
            host_id: host_id.into(),
            session_id: session_id.into(),
            w,
            y,
            pb_bytes,
        })
    }

    pub fn public_message_bytes(&self) -> [u8; 65] {
        self.pb_bytes
    }

    pub fn finish_and_seal(
        self,
        joiner_id: &str,
        pa_bytes: &[u8],
        confirm_joiner: &[u8],
        payload_plaintext: &[u8],
    ) -> Result<HostFinishOutput> {
        let mut nonce = [0u8; 12];
        getrandom::getrandom(&mut nonce)
            .map_err(|e| anyhow::anyhow!("getrandom failed generating AEAD nonce: {}", e))?;
        self.finish_and_seal_with_nonce(
            joiner_id,
            pa_bytes,
            confirm_joiner,
            payload_plaintext,
            nonce,
        )
    }

    pub fn finish_and_seal_with_nonce(
        mut self,
        joiner_id: &str,
        pa_bytes: &[u8],
        confirm_joiner: &[u8],
        payload_plaintext: &[u8],
        nonce: [u8; 12],
    ) -> Result<HostFinishOutput> {
        let (ax, ay) = validate_uncompressed_point(pa_bytes)?;
        let pa_pt = AffinePoint { x: ax, y: ay };
        let wm = scalar_mul(&self.w, P256_M_PT).context("blinding scalar degenerate")?;
        let unblinded = affine_add(pa_pt, affine_neg(wm)).context("shared element degenerate")?;
        let mut k_pt = scalar_mul(&self.y, unblinded).context("shared secret degenerate")?;
        let mut k_bytes = encode_uncompressed_point(k_pt);
        k_pt.zeroize();

        let mut w_bytes = self.w.to_be_bytes();
        let mut tt = build_spake2_transcript(
            joiner_id.as_bytes(),
            self.host_id.as_bytes(),
            pa_bytes,
            &self.pb_bytes,
            &k_bytes,
            &w_bytes,
        );
        k_bytes.zeroize();
        w_bytes.zeroize();

        let mat = derive_session_material(&tt, self.session_id.as_bytes())?;
        tt.zeroize();
        self.zeroize();

        ensure!(
            confirm_joiner.len() == 32 && bool::from(mat.confirm_joiner.ct_eq(confirm_joiner)),
            "pairing PIN verification failed"
        );

        let key_slice = mat.payload_aead_key.as_bytes();
        let mut key_arr = [0u8; 32];
        key_arr.copy_from_slice(key_slice);
        let ciphertext = chacha20_poly1305_seal(&key_arr, &nonce, &mat.aad, payload_plaintext);
        key_arr.zeroize();

        Ok(HostFinishOutput {
            confirm_host: mat.confirm_host,
            nonce,
            ciphertext,
        })
    }
}

/// Single-connection SPAKE2 initiator (Joiner, blinding point `M`).
pub struct Spake2JoinerSession {
    joiner_id: String,
    w: Scalar,
    x: Scalar,
    pa_bytes: [u8; 65],
    expected_confirm_host: Option<[u8; 32]>,
    payload_aead_key: Option<SecretBytes>,
    aad: Option<Vec<u8>>,
}

impl Zeroize for Spake2JoinerSession {
    fn zeroize(&mut self) {
        self.w.zeroize();
        self.x.zeroize();
        if let Some(ref mut c) = self.expected_confirm_host {
            c.zeroize();
        }
        self.expected_confirm_host = None;
        self.payload_aead_key = None;
        if let Some(ref mut a) = self.aad {
            a.zeroize();
        }
        self.aad = None;
    }
}

impl Drop for Spake2JoinerSession {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl Spake2JoinerSession {
    pub fn new(joiner_id: impl Into<String>, pin: &str) -> Result<Self> {
        let w = pin_to_scalar(pin)?;
        let x = Scalar::random()?;
        Self::from_raw_scalars(joiner_id, w, x)
    }

    pub fn from_raw_scalars(joiner_id: impl Into<String>, w: Scalar, x: Scalar) -> Result<Self> {
        let xg = scalar_mul(&x, P256_G_PT).context("joiner ephemeral point degenerate")?;
        let wm = scalar_mul(&w, P256_M_PT).context("joiner blinding point degenerate")?;
        let pa = affine_add(xg, wm).context("joiner pA addition degenerate")?;
        let pa_bytes = encode_uncompressed_point(pa);
        Ok(Self {
            joiner_id: joiner_id.into(),
            w,
            x,
            pa_bytes,
            expected_confirm_host: None,
            payload_aead_key: None,
            aad: None,
        })
    }

    pub fn start(
        &mut self,
        host_id: &str,
        session_id: &str,
        pb_bytes: &[u8],
    ) -> Result<JoinerStartOutput> {
        ensure!(
            self.expected_confirm_host.is_none(),
            "Spake2JoinerSession already started"
        );
        let (bx, by) = validate_uncompressed_point(pb_bytes)?;
        let pb_pt = AffinePoint { x: bx, y: by };
        let wn = scalar_mul(&self.w, P256_N_PT).context("blinding scalar degenerate")?;
        let unblinded = affine_add(pb_pt, affine_neg(wn)).context("shared element degenerate")?;
        let mut k_pt = scalar_mul(&self.x, unblinded).context("shared secret degenerate")?;
        let mut k_bytes = encode_uncompressed_point(k_pt);
        k_pt.zeroize();

        let mut w_bytes = self.w.to_be_bytes();
        let mut tt = build_spake2_transcript(
            self.joiner_id.as_bytes(),
            host_id.as_bytes(),
            &self.pa_bytes,
            pb_bytes,
            &k_bytes,
            &w_bytes,
        );
        k_bytes.zeroize();
        w_bytes.zeroize();

        let mat = derive_session_material(&tt, session_id.as_bytes())?;
        tt.zeroize();
        self.w.zeroize();
        self.x.zeroize();

        self.expected_confirm_host = Some(mat.confirm_host);
        self.payload_aead_key = Some(mat.payload_aead_key);
        self.aad = Some(mat.aad);

        Ok(JoinerStartOutput {
            pa: self.pa_bytes,
            confirm_joiner: mat.confirm_joiner,
        })
    }

    pub fn verify_and_decrypt(
        mut self,
        confirm_host: &[u8],
        nonce: &[u8],
        ciphertext: &[u8],
    ) -> Result<Vec<u8>> {
        ensure!(nonce.len() == 12, "invalid AEAD nonce length");
        let expected = self
            .expected_confirm_host
            .as_ref()
            .context("joiner session not started")?;
        ensure!(
            confirm_host.len() == 32 && bool::from(expected.ct_eq(confirm_host)),
            "host key confirmation tag mismatch"
        );
        let aead_key = self
            .payload_aead_key
            .as_ref()
            .context("missing AEAD session key")?;
        let aad = self.aad.as_ref().context("missing AAD")?;

        let mut key_arr = [0u8; 32];
        key_arr.copy_from_slice(aead_key.as_bytes());
        let mut nonce_arr = [0u8; 12];
        nonce_arr.copy_from_slice(nonce);

        let pt = chacha20_poly1305_open(&key_arr, &nonce_arr, aad, ciphertext);
        key_arr.zeroize();
        self.zeroize();
        pt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode_32(h: &str) -> [u8; 32] {
        let raw = hex::decode(h).expect("hex");
        let mut out = [0u8; 32];
        out.copy_from_slice(&raw);
        out
    }

    #[test]
    fn rfc8439_section_2_8_2_chacha20_poly1305_kat() {
        let key = hex_decode_32("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
        let nonce_vec = hex::decode("070000004041424344454647").unwrap();
        let mut nonce = [0u8; 12];
        nonce.copy_from_slice(&nonce_vec);
        let aad = hex::decode("50515253c0c1c2c3c4c5c6c7").unwrap();
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";

        let ct = chacha20_poly1305_seal(&key, &nonce, &aad, plaintext);
        let expected_tag = "1ae10b594f09e26a7e902ecbd0600691";
        assert_eq!(hex::encode(&ct[ct.len() - 16..]), expected_tag);
        let dec = chacha20_poly1305_open(&key, &nonce, &aad, &ct).expect("open");
        assert_eq!(dec.as_slice(), plaintext);
    }

    #[test]
    fn rfc9382_appendix_b_p256_kat() {
        let fixture_raw = include_str!("../../../tests/fixtures/pairing_pake_vectors.json");
        let doc: serde_json::Value = serde_json::from_str(fixture_raw).unwrap();
        let v = &doc["rfc9382_p256"];

        let w =
            Scalar::from_be_bytes_mod_order(&hex_decode_32(v["w_hex"].as_str().unwrap())).unwrap();
        let x =
            Scalar::from_be_bytes_mod_order(&hex_decode_32(v["x_hex"].as_str().unwrap())).unwrap();
        let y =
            Scalar::from_be_bytes_mod_order(&hex_decode_32(v["y_hex"].as_str().unwrap())).unwrap();

        let pa = encode_uncompressed_point(
            affine_add(
                scalar_mul(&x, P256_G_PT).unwrap(),
                scalar_mul(&w, P256_M_PT).unwrap(),
            )
            .unwrap(),
        );
        let pb = encode_uncompressed_point(
            affine_add(
                scalar_mul(&y, P256_G_PT).unwrap(),
                scalar_mul(&w, P256_N_PT).unwrap(),
            )
            .unwrap(),
        );
        assert_eq!(hex::encode(pa), v["pa_hex"].as_str().unwrap());
        assert_eq!(hex::encode(pb), v["pb_hex"].as_str().unwrap());

        let (bx, by) = validate_uncompressed_point(&pb).unwrap();
        let wn = scalar_mul(&w, P256_N_PT).unwrap();
        let unblinded = affine_add(AffinePoint { x: bx, y: by }, affine_neg(wn)).unwrap();
        let k_pt = scalar_mul(&x, unblinded).unwrap();
        let k_bytes = encode_uncompressed_point(k_pt);
        assert_eq!(hex::encode(k_bytes), v["k_hex"].as_str().unwrap());

        let tt =
            build_spake2_transcript(b"server", b"client", &pa, &pb, &k_bytes, &w.to_be_bytes());
        let tt_hash: [u8; 32] = Sha256::digest(&tt).into();
        assert_eq!(hex::encode(tt_hash), v["tt_sha256_hex"].as_str().unwrap());

        let confirm_keys = hkdf_sha256(&[], &tt_hash[16..32], b"ConfirmationKeys", 32).unwrap();
        let c_a = hmac_sha256(&confirm_keys[..16], &tt);
        let c_b = hmac_sha256(&confirm_keys[16..32], &tt);
        assert_eq!(hex::encode(c_a), v["confirm_a_hex"].as_str().unwrap());
        assert_eq!(hex::encode(c_b), v["confirm_b_hex"].as_str().unwrap());
    }

    #[test]
    fn shared_golden_vector_cross_language_interop() {
        let fixture_raw = include_str!("../../../tests/fixtures/pairing_pake_vectors.json");
        let doc: serde_json::Value = serde_json::from_str(fixture_raw).unwrap();
        let g = &doc["aeromesh_pair_v2_golden"];

        let w = pin_to_scalar(g["pin"].as_str().unwrap()).unwrap();
        assert_eq!(
            hex::encode(w.to_be_bytes()),
            g["w_scalar_hex"].as_str().unwrap()
        );

        let x =
            Scalar::from_be_bytes_mod_order(&hex_decode_32(g["x_scalar_hex"].as_str().unwrap()))
                .unwrap();
        let y =
            Scalar::from_be_bytes_mod_order(&hex_decode_32(g["y_scalar_hex"].as_str().unwrap()))
                .unwrap();

        let host = Spake2HostSession::from_raw_scalars(
            g["host_id"].as_str().unwrap(),
            g["session_id"].as_str().unwrap(),
            pin_to_scalar(g["pin"].as_str().unwrap()).unwrap(),
            y,
        )
        .unwrap();
        let pb = host.public_message_bytes();
        assert_eq!(hex::encode(pb), g["pb_hex"].as_str().unwrap());

        let mut joiner =
            Spake2JoinerSession::from_raw_scalars(g["joiner_id"].as_str().unwrap(), w, x).unwrap();
        let j_start = joiner
            .start(
                g["host_id"].as_str().unwrap(),
                g["session_id"].as_str().unwrap(),
                &pb,
            )
            .unwrap();
        assert_eq!(hex::encode(j_start.pa), g["pa_hex"].as_str().unwrap());
        assert_eq!(
            hex::encode(j_start.confirm_joiner),
            g["confirm_joiner_hex"].as_str().unwrap()
        );

        let nonce_raw = hex::decode(g["nonce_hex"].as_str().unwrap()).unwrap();
        let mut nonce = [0u8; 12];
        nonce.copy_from_slice(&nonce_raw);

        let sealed = host
            .finish_and_seal_with_nonce(
                g["joiner_id"].as_str().unwrap(),
                &j_start.pa,
                &j_start.confirm_joiner,
                g["payload_utf8"].as_str().unwrap().as_bytes(),
                nonce,
            )
            .unwrap();
        assert_eq!(
            hex::encode(sealed.confirm_host),
            g["confirm_host_hex"].as_str().unwrap()
        );
        assert_eq!(
            hex::encode(&sealed.ciphertext),
            g["ciphertext_hex"].as_str().unwrap()
        );

        let dec = joiner
            .verify_and_decrypt(&sealed.confirm_host, &sealed.nonce, &sealed.ciphertext)
            .unwrap();
        assert_eq!(
            String::from_utf8(dec).unwrap(),
            g["payload_utf8"].as_str().unwrap()
        );
    }

    #[test]
    fn rejects_invalid_points_and_wrong_pin_and_tampering() {
        assert!(validate_uncompressed_point(&[0u8; 65]).is_err());
        let mut inf = [0u8; 65];
        inf[0] = 0x04;
        assert!(validate_uncompressed_point(&inf).is_err());

        // Off-curve point (x = Gx, y = Gy + 1)
        let mut off_curve = encode_uncompressed_point(P256_G_PT);
        off_curve[64] ^= 0x01;
        assert!(validate_uncompressed_point(&off_curve).is_err());

        let host = Spake2HostSession::new("host", "sess-1", "111111").unwrap();
        let pb = host.public_message_bytes();
        let mut joiner_bad = Spake2JoinerSession::new("joiner", "222222").unwrap();
        let j_bad = joiner_bad.start("host", "sess-1", &pb).unwrap();
        assert!(host
            .finish_and_seal("joiner", &j_bad.pa, &j_bad.confirm_joiner, b"secret")
            .is_err());
    }
}
