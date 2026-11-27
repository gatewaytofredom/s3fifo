//! ARM64 NEON 16-byte SwissTable control-byte group matching.

use core::arch::aarch64::{
    uint8x16_t, vaddv_u8, vandq_u8, vceqq_u8, vcltzq_s8, vdupq_n_u8, vget_high_u8, vget_low_u8,
    vld1q_u8, vreinterpretq_s8_u8,
};

/// Bit-position weights for reducing 16 lane masks (`0x00` / `0xFF`) to a `u16` bitmask:
/// low 8 bytes map to bits `0..8` and high 8 bytes map to bits `8..16`.
const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Reduces a 16-byte NEON comparison mask (each lane `0x00` or `0xFF`) to a `u16` bitmask
/// where bit `i` corresponds to lane `i`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn movemask(cmp: uint8x16_t) -> u16 {
    // SAFETY: `BIT_MASK` is a valid 16-byte static array.
    let weights = unsafe { vld1q_u8(BIT_MASK.as_ptr()) };
    let masked = vandq_u8(cmp, weights);
    let lo = vaddv_u8(vget_low_u8(masked)) as u16;
    let hi = vaddv_u8(vget_high_u8(masked)) as u16;
    lo | (hi << 8)
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn match_byte_neon(group: &[u8; 16], byte: u8) -> u16 {
    // SAFETY: `group` is a valid 16-byte reference; `vld1q_u8` performs an unaligned load.
    let v = unsafe { vld1q_u8(group.as_ptr()) };
    let cmp = vceqq_u8(v, vdupq_n_u8(byte));
    // SAFETY: Executing under `neon` target feature.
    unsafe { movemask(cmp) }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn match_empty_or_deleted_neon(group: &[u8; 16]) -> u16 {
    // SAFETY: `group` is a valid 16-byte reference; `vld1q_u8` performs an unaligned load.
    let v = unsafe { vld1q_u8(group.as_ptr()) };
    // Signed `< 0` tests the MSB (`0x80`), which is set iff the slot is EMPTY or DELETED.
    let cmp = vcltzq_s8(vreinterpretq_s8_u8(v));
    // SAFETY: Executing under `neon` target feature.
    unsafe { movemask(cmp) }
}

/// Returns a 16-bit mask where bit `i` is 1 iff `group[i] == byte`.
#[inline]
pub(crate) fn match_byte(group: &[u8; 16], byte: u8) -> u16 {
    // SAFETY: `aarch64` NEON module is only compiled when NEON is available.
    unsafe { match_byte_neon(group, byte) }
}

/// Returns a 16-bit mask where bit `i` is 1 iff `group[i] == EMPTY` (`0x80`).
#[inline]
pub(crate) fn match_empty(group: &[u8; 16]) -> u16 {
    match_byte(group, super::EMPTY)
}

/// Returns a 16-bit mask where bit `i` is 1 iff `group[i]` is `EMPTY` or `DELETED` (`group[i] & 0x80 != 0`).
#[inline]
pub(crate) fn match_empty_or_deleted(group: &[u8; 16]) -> u16 {
    // SAFETY: `aarch64` NEON module is only compiled when NEON is available.
    unsafe { match_empty_or_deleted_neon(group) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{scalar, DELETED, EMPTY};

    #[test]
    fn match_byte_all_positions_and_values() {
        for byte in 0u8..=u8::MAX {
            let fill = byte ^ 0x55;
            for pos in 0..16 {
                let mut group = [fill; 16];
                group[pos] = byte;
                let expected = 1u16 << pos;
                assert_eq!(match_byte(&group, byte), expected);
                assert_eq!(match_byte(&group, byte), scalar::match_byte(&group, byte));
            }

            let all_match = [byte; 16];
            assert_eq!(match_byte(&all_match, byte), 0xFFFF);
            assert_eq!(
                match_byte(&all_match, byte),
                scalar::match_byte(&all_match, byte)
            );
            assert_eq!(match_byte(&all_match, fill), 0x0000);
            assert_eq!(
                match_byte(&all_match, fill),
                scalar::match_byte(&all_match, fill)
            );
        }
    }

    #[test]
    fn match_byte_multi_bit_and_unaligned() {
        let patterns: [u16; 9] = [
            0x0000, 0x0001, 0x0080, 0x0100, 0x8000, 0x00FF, 0xFF00, 0xAAAA, 0x5555,
        ];
        for &pat in &patterns {
            let mut buf = [0u8; 17];
            for i in 0..16 {
                buf[i + 1] = if (pat >> i) & 1 != 0 { 0x3C } else { i as u8 };
            }
            let group: &[u8; 16] = (&buf[1..17]).try_into().unwrap();
            assert_eq!(match_byte(group, 0x3C), pat);
            assert_eq!(match_byte(group, 0x3C), scalar::match_byte(group, 0x3C));
        }
    }

    #[test]
    fn match_empty_all_positions_and_non_empty_bytes() {
        for fill in 0u8..=u8::MAX {
            if fill == EMPTY {
                continue;
            }
            let none_empty = [fill; 16];
            assert_eq!(match_empty(&none_empty), 0x0000);
            assert_eq!(match_empty(&none_empty), scalar::match_empty(&none_empty));

            for pos in 0..16 {
                let mut group = [fill; 16];
                group[pos] = EMPTY;
                let expected = 1u16 << pos;
                assert_eq!(match_empty(&group), expected);
                assert_eq!(match_empty(&group), scalar::match_empty(&group));
            }
        }

        let all_empty = [EMPTY; 16];
        assert_eq!(match_empty(&all_empty), 0xFFFF);
        assert_eq!(match_empty(&all_empty), scalar::match_empty(&all_empty));

        let mixed = [
            EMPTY, 0x00, DELETED, 0x7F, 0x81, 0xFF, EMPTY, 0x12, 0x34, EMPTY, DELETED, 0x80, 0xFE,
            0x01, 0x7E, EMPTY,
        ];
        assert_eq!(match_empty(&mixed), scalar::match_empty(&mixed));
    }

    #[test]
    fn match_empty_or_deleted_all_positions_and_values() {
        for val in 0u8..=u8::MAX {
            let expected_hit = (val & 0x80) != 0;
            for pos in 0..16 {
                // Non-matching background (`0x00`): only `pos` can match.
                let mut group_zero_bg = [0x00u8; 16];
                group_zero_bg[pos] = val;
                let expected_zero_bg = if expected_hit { 1u16 << pos } else { 0 };
                assert_eq!(match_empty_or_deleted(&group_zero_bg), expected_zero_bg);
                assert_eq!(
                    match_empty_or_deleted(&group_zero_bg),
                    scalar::match_empty_or_deleted(&group_zero_bg)
                );

                // Matching background (`EMPTY`): all bits except possibly `pos` match.
                let mut group_empty_bg = [EMPTY; 16];
                group_empty_bg[pos] = val;
                let expected_empty_bg = if expected_hit {
                    0xFFFF
                } else {
                    0xFFFF ^ (1u16 << pos)
                };
                assert_eq!(match_empty_or_deleted(&group_empty_bg), expected_empty_bg);
                assert_eq!(
                    match_empty_or_deleted(&group_empty_bg),
                    scalar::match_empty_or_deleted(&group_empty_bg)
                );
            }
        }

        let mixed = [
            0x00, EMPTY, 0x7F, DELETED, 0x80, 0x81, 0x01, 0xFF, 0x7E, 0xFE, 0x40, 0xC0, 0x20, 0xA0,
            0x10, 0x90,
        ];
        assert_eq!(
            match_empty_or_deleted(&mixed),
            scalar::match_empty_or_deleted(&mixed)
        );
    }
}
