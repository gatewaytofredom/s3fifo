//! Pure-Rust 8-byte SWAR (SIMD Within A Register) group probing.

use crate::table::EMPTY;

const LO: u64 = 0x0101_0101_0101_0101;
const HI: u64 = 0x8080_8080_8080_8080;
const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const PACK_MAGIC: u64 = 0x0002_0408_1020_4081;

#[inline]
fn pack_msb(mask: u64) -> u8 {
    (mask.wrapping_mul(PACK_MAGIC) >> 56) as u8
}

#[inline]
fn match_byte_u64(v: u64, byte: u8) -> u8 {
    let x = v ^ (LO * (byte as u64));
    let non_zero_low7 = (x & LOW7) + LOW7;
    let msb = !(non_zero_low7 | x) & HI;
    pack_msb(msb)
}

/// Returns a 16-bit bitmask where bit `i` is 1 iff `group[i] == byte`.
#[inline]
pub(crate) fn match_byte(group: &[u8; 16], byte: u8) -> u16 {
    let lo = u64::from_le_bytes([
        group[0], group[1], group[2], group[3], group[4], group[5], group[6], group[7],
    ]);
    let hi = u64::from_le_bytes([
        group[8], group[9], group[10], group[11], group[12], group[13], group[14], group[15],
    ]);
    (match_byte_u64(lo, byte) as u16) | ((match_byte_u64(hi, byte) as u16) << 8)
}

/// Returns a 16-bit bitmask where bit `i` is 1 iff `group[i] == EMPTY` (`0x80`).
#[inline]
pub(crate) fn match_empty(group: &[u8; 16]) -> u16 {
    match_byte(group, EMPTY)
}

/// Returns a 16-bit bitmask where bit `i` is 1 iff `group[i] & 0x80 != 0` (`EMPTY` or `DELETED`).
#[inline]
pub(crate) fn match_empty_or_deleted(group: &[u8; 16]) -> u16 {
    let lo = u64::from_le_bytes([
        group[0], group[1], group[2], group[3], group[4], group[5], group[6], group[7],
    ]);
    let hi = u64::from_le_bytes([
        group[8], group[9], group[10], group[11], group[12], group[13], group[14], group[15],
    ]);
    (pack_msb(lo & HI) as u16) | ((pack_msb(hi & HI) as u16) << 8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{DELETED, EMPTY};

    fn ref_match_byte(group: &[u8; 16], byte: u8) -> u16 {
        let mut mask = 0u16;
        for (i, &b) in group.iter().enumerate() {
            if b == byte {
                mask |= 1 << i;
            }
        }
        mask
    }

    #[test]
    fn swar_match_byte_exhaustive_patterns() {
        let patterns: [[u8; 16]; 5] = [
            [0x00; 16],
            [0xFF; 16],
            [
                0x00, 0x01, 0x00, 0x01, 0x7F, 0x80, 0xFE, 0x00, 0x02, 0x00, 0x01, 0x00, 0x80, 0x81,
                0xFE, 0x7F,
            ],
            [
                0x00, 0x00, 0x01, 0x02, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x01,
            ],
            [
                10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
            ],
        ];
        for group in &patterns {
            for target in [0x00u8, 0x01, 0x02, 0x7F, 0x80, 0x81, 0xFE, 0xFF, 10, 160] {
                assert_eq!(match_byte(group, target), ref_match_byte(group, target));
            }
            assert_eq!(match_empty(group), ref_match_byte(group, EMPTY));
            let expected_ed = group.iter().enumerate().fold(0u16, |acc, (i, &b)| {
                if b == EMPTY || b == DELETED || (b & 0x80 != 0) {
                    acc | (1 << i)
                } else {
                    acc
                }
            });
            assert_eq!(match_empty_or_deleted(group), expected_ed);
        }
    }
}
