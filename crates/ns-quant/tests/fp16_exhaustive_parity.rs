use ns_quant::{f16_bits_to_f32, f32_to_f16_bits};

// An arithmetic reference avoids repeating either production bit-manipulation algorithm.
// Every finite binary16 value, and every midpoint, is represented exactly by f32.
fn magnitude(bits: u16) -> f32 {
    let fraction = bits & 0x03ff;
    let exponent = i32::from(bits >> 10);
    if exponent == 0 {
        f32::from(fraction) * 2.0_f32.powi(-24)
    } else {
        f32::from(1024 + fraction) * 2.0_f32.powi(exponent - 25)
    }
}

#[test]
fn every_finite_half_exactly_matches_its_arithmetic_value() {
    for bits in 0..=0x7bff_u16 {
        let v = magnitude(bits);
        for (x, s) in [(v, 0), (-v, 0x8000)] {
            assert_eq!(f16_bits_to_f32(bits | s).to_bits(), x.to_bits());
            assert_eq!(f32_to_f16_bits(x), bits | s);
        }
    }
}

#[test]
fn every_halfway_point_rounds_to_even_and_neighbors_round_to_nearest() {
    for lower in 0..=0x7bff_u16 {
        let upper = lower + 1;
        // The overflow threshold lies midway between 65504 and the hypothetical 65536.
        let hi = if upper == 0x7c00 {
            65536.0
        } else {
            magnitude(upper)
        };
        let midpoint = (magnitude(lower) + hi) * 0.5;
        let tie = if lower & 1 == 0 { lower } else { upper };
        for (v, expected) in [
            (f32::from_bits(midpoint.to_bits() - 1), lower),
            (midpoint, tie),
            (f32::from_bits(midpoint.to_bits() + 1), upper),
        ] {
            assert_eq!(f32_to_f16_bits(v), expected, "{lower:#06x} at {v}");
            assert_eq!(
                f32_to_f16_bits(-v),
                expected | 0x8000,
                "{lower:#06x} at -{v}"
            );
        }
    }
}
