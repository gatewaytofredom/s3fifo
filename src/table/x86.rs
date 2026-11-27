//! x86-64 SSE2 (16-byte) and AVX2 (32-byte) SwissTable control-byte group probing.

use core::arch::x86_64::{
    __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
};
#[cfg(any(target_feature = "avx2", feature = "std"))]
use core::arch::x86_64::{
    __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
};

/// Returns a 16-bit bitmask where bit `i` is `1` iff `group[i] == byte`.
#[inline]
pub(crate) fn match_byte(group: &[u8; 16], byte: u8) -> u16 {
    // SAFETY: `sse2` is baseline on all x86_64 targets, and `group` is a valid 16-byte array.
    unsafe {
        let v = _mm_loadu_si128(group.as_ptr().cast::<__m128i>());
        let needle = _mm_set1_epi8(byte as i8);
        let cmp = _mm_cmpeq_epi8(v, needle);
        _mm_movemask_epi8(cmp) as u16
    }
}

/// Returns a 16-bit bitmask where bit `i` is `1` iff `group[i] == super::EMPTY` (`0x80`).
#[inline]
pub(crate) fn match_empty(group: &[u8; 16]) -> u16 {
    match_byte(group, super::EMPTY)
}

/// Returns a 16-bit bitmask where bit `i` is `1` iff `group[i]` is `EMPTY` or `DELETED`
/// (`group[i] & 0x80 != 0`).
#[inline]
pub(crate) fn match_empty_or_deleted(group: &[u8; 16]) -> u16 {
    // SAFETY: `sse2` is baseline on all x86_64 targets, and `group` is a valid 16-byte array.
    unsafe {
        let v = _mm_loadu_si128(group.as_ptr().cast::<__m128i>());
        _mm_movemask_epi8(v) as u16
    }
}

/// AVX2 32-byte `match_byte` kernel.
#[cfg(any(target_feature = "avx2", feature = "std"))]
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn match_byte_32_avx2(group: &[u8; 32], byte: u8) -> u32 {
    // SAFETY: Caller ensures AVX2 is supported; `group` is a valid 32-byte array.
    #[allow(unused_unsafe)]
    unsafe {
        let v = _mm256_loadu_si256(group.as_ptr().cast::<__m256i>());
        let needle = _mm256_set1_epi8(byte as i8);
        let cmp = _mm256_cmpeq_epi8(v, needle);
        _mm256_movemask_epi8(cmp) as u32
    }
}

/// AVX2 32-byte `match_empty` kernel.
#[cfg(any(target_feature = "avx2", feature = "std"))]
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn match_empty_32_avx2(group: &[u8; 32]) -> u32 {
    // SAFETY: Caller ensures AVX2 is supported.
    #[allow(unused_unsafe)]
    unsafe {
        match_byte_32_avx2(group, super::EMPTY)
    }
}

/// AVX2 32-byte `match_empty_or_deleted` kernel.
#[cfg(any(target_feature = "avx2", feature = "std"))]
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn match_empty_or_deleted_32_avx2(group: &[u8; 32]) -> u32 {
    // SAFETY: Caller ensures AVX2 is supported; `group` is a valid 32-byte array.
    #[allow(unused_unsafe)]
    unsafe {
        let v = _mm256_loadu_si256(group.as_ptr().cast::<__m256i>());
        _mm256_movemask_epi8(v) as u32
    }
}

/// Combines two 16-byte SSE2 matches over a 32-byte group into a 32-bit bitmask.
#[cfg(any(not(target_feature = "avx2"), test))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn match_32_via_16(group: &[u8; 32], f: impl Fn(&[u8; 16]) -> u16) -> u32 {
    let (lo, hi) = group.split_at(16);
    let lo: &[u8; 16] = lo.try_into().unwrap();
    let hi: &[u8; 16] = hi.try_into().unwrap();
    (f(lo) as u32) | ((f(hi) as u32) << 16)
}

#[cfg(any(not(target_feature = "avx2"), test))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn match_byte_32_sse2(group: &[u8; 32], byte: u8) -> u32 {
    match_32_via_16(group, |g| match_byte(g, byte))
}

#[cfg(any(not(target_feature = "avx2"), test))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn match_empty_32_sse2(group: &[u8; 32]) -> u32 {
    match_32_via_16(group, match_empty)
}

#[cfg(any(not(target_feature = "avx2"), test))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn match_empty_or_deleted_32_sse2(group: &[u8; 32]) -> u32 {
    match_32_via_16(group, match_empty_or_deleted)
}

/// Returns a 32-bit bitmask where bit `i` is `1` iff `group[i] == byte`.
///
/// Uses AVX2 directly when compiled with `+avx2`, runtime AVX2 detection under `std`,
/// or two 16-byte SSE2 operations under `no_std` without compile-time `+avx2`.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn match_byte_32(group: &[u8; 32], byte: u8) -> u32 {
    #[cfg(target_feature = "avx2")]
    {
        // SAFETY: `target_feature = "avx2"` is enabled at compile time.
        unsafe { match_byte_32_avx2(group, byte) }
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime CPUID check verified AVX2 support.
            unsafe { match_byte_32_avx2(group, byte) }
        } else {
            match_byte_32_sse2(group, byte)
        }
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        match_byte_32_sse2(group, byte)
    }
}

/// Returns a 32-bit bitmask where bit `i` is `1` iff `group[i] == super::EMPTY` (`0x80`).
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn match_empty_32(group: &[u8; 32]) -> u32 {
    #[cfg(target_feature = "avx2")]
    {
        // SAFETY: `target_feature = "avx2"` is enabled at compile time.
        unsafe { match_empty_32_avx2(group) }
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime CPUID check verified AVX2 support.
            unsafe { match_empty_32_avx2(group) }
        } else {
            match_empty_32_sse2(group)
        }
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        match_empty_32_sse2(group)
    }
}

/// Returns a 32-bit bitmask where bit `i` is `1` iff `group[i]` is `EMPTY` or `DELETED`
/// (`group[i] & 0x80 != 0`).
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn match_empty_or_deleted_32(group: &[u8; 32]) -> u32 {
    #[cfg(target_feature = "avx2")]
    {
        // SAFETY: `target_feature = "avx2"` is enabled at compile time.
        unsafe { match_empty_or_deleted_32_avx2(group) }
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime CPUID check verified AVX2 support.
            unsafe { match_empty_or_deleted_32_avx2(group) }
        } else {
            match_empty_or_deleted_32_sse2(group)
        }
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        match_empty_or_deleted_32_sse2(group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{scalar, DELETED, EMPTY};

    fn scalar_32(group: &[u8; 32], f: impl Fn(&[u8; 16]) -> u16) -> u32 {
        let (lo, hi) = group.split_at(16);
        let lo: &[u8; 16] = lo.try_into().unwrap();
        let hi: &[u8; 16] = hi.try_into().unwrap();
        (f(lo) as u32) | ((f(hi) as u32) << 16)
    }

    #[test]
    fn match_byte_16_exhaustive_bits_and_bytes() {
        for target in 0x00u8..=0xFF {
            let other = target ^ 0x01;
            let other_msb = target ^ 0x80;

            assert_eq!(match_byte(&[target; 16], target), 0xFFFF);
            assert_eq!(
                match_byte(&[target; 16], target),
                scalar::match_byte(&[target; 16], target)
            );
            assert_eq!(match_byte(&[other; 16], target), 0x0000);
            assert_eq!(
                match_byte(&[other; 16], target),
                scalar::match_byte(&[other; 16], target)
            );

            for pos in 0..16 {
                let mut single_hit = [other; 16];
                single_hit[pos] = target;
                let expected_hit = 1u16 << pos;
                assert_eq!(match_byte(&single_hit, target), expected_hit);
                assert_eq!(
                    match_byte(&single_hit, target),
                    scalar::match_byte(&single_hit, target)
                );

                let mut single_hit_msb = [other_msb; 16];
                single_hit_msb[pos] = target;
                assert_eq!(match_byte(&single_hit_msb, target), expected_hit);
                assert_eq!(
                    match_byte(&single_hit_msb, target),
                    scalar::match_byte(&single_hit_msb, target)
                );

                let mut single_miss = [target; 16];
                single_miss[pos] = other;
                let expected_miss = !(1u16 << pos);
                assert_eq!(match_byte(&single_miss, target), expected_miss);
                assert_eq!(
                    match_byte(&single_miss, target),
                    scalar::match_byte(&single_miss, target)
                );
            }
        }

        // Sweep all 256 byte values in 16-byte chunks and probe every target 0x00..=0xFF.
        for chunk_start in (0..=240).step_by(16) {
            let mut group = [0u8; 16];
            for (i, slot) in group.iter_mut().enumerate() {
                *slot = (chunk_start + i) as u8;
            }
            for target in 0x00u8..=0xFF {
                assert_eq!(match_byte(&group, target), scalar::match_byte(&group, target));
            }
        }
    }

    #[test]
    fn match_empty_16_exhaustive_bits_and_bytes() {
        assert_eq!(match_empty(&[EMPTY; 16]), 0xFFFF);
        assert_eq!(match_empty(&[DELETED; 16]), 0x0000);

        for byte in 0x00u8..=0xFF {
            let expected_if_single = if byte == EMPTY { 1u16 } else { 0u16 };
            for pos in 0..16 {
                let mut group = [0x00u8; 16];
                group[pos] = byte;
                let got = match_empty(&group);
                assert_eq!(got, expected_if_single << pos);
                assert_eq!(got, scalar::match_empty(&group));

                let mut group_empty_bg = [EMPTY; 16];
                group_empty_bg[pos] = byte;
                let got_bg = match_empty(&group_empty_bg);
                let expected_bg = if byte == EMPTY { 0xFFFF } else { !(1u16 << pos) };
                assert_eq!(got_bg, expected_bg);
                assert_eq!(got_bg, scalar::match_empty(&group_empty_bg));
            }
        }
    }

    #[test]
    fn match_empty_or_deleted_16_exhaustive_bits_and_bytes() {
        assert_eq!(match_empty_or_deleted(&[EMPTY; 16]), 0xFFFF);
        assert_eq!(match_empty_or_deleted(&[DELETED; 16]), 0xFFFF);
        assert_eq!(match_empty_or_deleted(&[0x7F; 16]), 0x0000);

        for byte in 0x00u8..=0xFF {
            let is_ctrl = byte & 0x80 != 0;
            for pos in 0..16 {
                let mut group = [0x00u8; 16];
                group[pos] = byte;
                let got = match_empty_or_deleted(&group);
                assert_eq!(got, if is_ctrl { 1u16 << pos } else { 0 });
                assert_eq!(got, scalar::match_empty_or_deleted(&group));

                let mut group_ctrl_bg = [DELETED; 16];
                group_ctrl_bg[pos] = byte;
                let got_bg = match_empty_or_deleted(&group_ctrl_bg);
                assert_eq!(got_bg, if is_ctrl { 0xFFFF } else { !(1u16 << pos) });
                assert_eq!(got_bg, scalar::match_empty_or_deleted(&group_ctrl_bg));
            }
        }
    }

    #[test]
    fn match_32_exhaustive_bits_and_bytes() {
        for target in 0x00u8..=0xFF {
            let other = target ^ 0x01;

            let all_hit = [target; 32];
            let expected_all = scalar_32(&all_hit, |g| scalar::match_byte(g, target));
            assert_eq!(expected_all, u32::MAX);
            assert_eq!(match_byte_32(&all_hit, target), expected_all);
            assert_eq!(match_byte_32_sse2(&all_hit, target), expected_all);

            for pos in 0..32 {
                let mut single_hit = [other; 32];
                single_hit[pos] = target;
                let expected_hit = scalar_32(&single_hit, |g| scalar::match_byte(g, target));
                assert_eq!(expected_hit, 1u32 << pos);
                assert_eq!(match_byte_32(&single_hit, target), expected_hit);
                assert_eq!(match_byte_32_sse2(&single_hit, target), expected_hit);

                let mut single_miss = [target; 32];
                single_miss[pos] = other;
                let expected_miss = scalar_32(&single_miss, |g| scalar::match_byte(g, target));
                assert_eq!(expected_miss, !(1u32 << pos));
                assert_eq!(match_byte_32(&single_miss, target), expected_miss);
                assert_eq!(match_byte_32_sse2(&single_miss, target), expected_miss);

                #[cfg(feature = "std")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: Verified AVX2 support via `is_x86_feature_detected!("avx2")`.
                    unsafe {
                        assert_eq!(match_byte_32_avx2(&single_hit, target), expected_hit);
                        assert_eq!(match_byte_32_avx2(&single_miss, target), expected_miss);
                    }
                }
            }
        }

        for byte in 0x00u8..=0xFF {
            let is_empty = byte == EMPTY;
            let is_ctrl = byte & 0x80 != 0;
            for pos in 0..32 {
                let mut group = [0x55u8; 32];
                group[pos] = byte;

                let exp_empty = scalar_32(&group, scalar::match_empty);
                assert_eq!(exp_empty, if is_empty { 1u32 << pos } else { 0 });
                assert_eq!(match_empty_32(&group), exp_empty);
                assert_eq!(match_empty_32_sse2(&group), exp_empty);

                let exp_eod = scalar_32(&group, scalar::match_empty_or_deleted);
                assert_eq!(exp_eod, if is_ctrl { 1u32 << pos } else { 0 });
                assert_eq!(match_empty_or_deleted_32(&group), exp_eod);
                assert_eq!(match_empty_or_deleted_32_sse2(&group), exp_eod);

                #[cfg(feature = "std")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: Verified AVX2 support via `is_x86_feature_detected!("avx2")`.
                    unsafe {
                        assert_eq!(match_empty_32_avx2(&group), exp_empty);
                        assert_eq!(match_empty_or_deleted_32_avx2(&group), exp_eod);
                    }
                }
            }
        }

        // Sweep all 256 byte values in 32-byte windows and probe every byte value.
        for chunk_start in (0..=224).step_by(32) {
            let mut group = [0u8; 32];
            for (i, slot) in group.iter_mut().enumerate() {
                *slot = (chunk_start + i) as u8;
            }
            for target in 0x00u8..=0xFF {
                let expected = scalar_32(&group, |g| scalar::match_byte(g, target));
                assert_eq!(match_byte_32(&group, target), expected);
                assert_eq!(match_byte_32_sse2(&group, target), expected);
            }
            let exp_empty = scalar_32(&group, scalar::match_empty);
            assert_eq!(match_empty_32(&group), exp_empty);
            assert_eq!(match_empty_32_sse2(&group), exp_empty);

            let exp_eod = scalar_32(&group, scalar::match_empty_or_deleted);
            assert_eq!(match_empty_or_deleted_32(&group), exp_eod);
            assert_eq!(match_empty_or_deleted_32_sse2(&group), exp_eod);
        }
    }
}
