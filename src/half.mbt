///|
/// A compact buffer can only carry one of the two 16-bit encodings.
#derive(Eq)
priv enum Half {
  Binary16
  BFloat16
}

///|
fn Half::dtype(self : Half) -> DType {
  match self {
    Binary16 => F16
    BFloat16 => BF16
  }
}

///|
/// Convert directly from Double. Rounding through Float first changes
/// which side of a midpoint a value lies on. Subnormals borrow bits from
/// the significand until even the implicit leading one is discarded.
fn Half::pack(self : Half, value : Double) -> UInt16 {
  let bits = value.reinterpret_as_uint64()
  let sign = ((bits >> 48) & 0x8000UL).to_uint()
  let exp = ((bits >> 52) & 0x7ffUL).to_int()
  let mantissa = bits & 0x000f_ffff_ffff_ffffUL
  let (width, bias) = match self {
    Binary16 => (10, 15)
    BFloat16 => (7, 127)
  }
  let limit = 2 * bias + 1
  let e = exp - 1023 + bias
  if e >= limit {
    let payload = if exp == 2047 && mantissa != 0UL {
      1U << (width - 1)
    } else {
      0U
    }
    return (sign | (limit.reinterpret_as_uint() << width) | payload).to_uint16()
  }
  if e < -width {
    return sign.to_uint16()
  }
  let shift = 52 - width + (1 - e).max(0)
  let sig = mantissa | (1UL << 52)
  // Round to nearest, ties to even. Adding the retained hidden bit also
  // handles carry from the largest subnormal and overflow to infinity.
  let bias_bits = (1UL << (shift - 1)) - 1UL + ((sig >> shift) & 1UL)
  let rounded = ((sig + bias_bits) >> shift).to_uint()
  let magnitude = ((e - 1).max(0).reinterpret_as_uint() << width) + rounded
  (sign | magnitude).to_uint16()
}

///|
fn Half::unpack(self : Half, code : UInt16) -> Double {
  let b = code.to_uint()
  if self is BFloat16 {
    return Float::reinterpret_from_uint(b << 16).to_double()
  }
  let exp = (b >> 10) & 31U
  let fraction = b & 1023U
  if exp == 0U {
    let x = fraction.to_double() * (1.0 / 16777216.0)
    return if b >= 0x8000U { -x } else { x }
  }
  let e = if exp == 31U { 255U } else { exp + 112U }
  Float::reinterpret_from_uint(
    ((b & 0x8000U) << 16) | (e << 23) | (fraction << 13),
  ).to_double()
}

///|
/// Only use this for already validated 16-bit storage.
fn packed_format(dtype : DType) -> Half {
  match dtype {
    F16 => Binary16
    BF16 => BFloat16
    F32 | F64 => abort("expected compact storage")
  }
}

///|
fn Half::generate(self : Half, n : Int32, init : (Int32) -> Double) -> Buffer {
  Compact(self, FixedArray::makei(n, i => self.pack(init(i))))
}

///|
/// BF16 shares the exponent of Float32. Bias the discarded half by the
/// parity of the retained part. Handle NaNs before the integer addition.
#inline
fn bfloat_bits(v : Float) -> UInt32 {
  let bits = v.reinterpret_as_uint()
  if (bits & 0x7fff_ffffU) > 0x7f80_0000U {
    return (bits & 0x8000_0000U) | 0x7fc0_0000U
  }
  (bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff_0000U
}

///|
/// Unit-stride runs include contiguous views with nonzero offsets.
fn Half::pack_run(
  self : Half,
  x : FixedArray[Float],
  y : FixedArray[UInt16],
  src : Int32,
  dst : Int32,
  n : Int32,
) -> Unit {
  if self is BFloat16 {
    let a = x.mut_view()
    let b = y.mut_view()
    for i in 0..<n {
      b.unsafe_set(
        dst + i,
        (bfloat_bits(a.unsafe_get(src + i)) >> 16).to_uint16(),
      )
    }
  } else if !native_pack_half(x, y, src, dst, n) {
    for i in 0..<n {
      y[dst + i] = self.pack(x[src + i].to_double())
    }
  }
}

///|
fn Half::unpack_run(
  self : Half,
  x : FixedArray[UInt16],
  y : FixedArray[Float],
  src : Int32,
  dst : Int32,
  n : Int32,
) -> Unit {
  if self is BFloat16 {
    let a = x.mut_view()
    let b = y.mut_view()
    for i in 0..<n {
      b.unsafe_set(
        dst + i,
        Float::reinterpret_from_uint(a.unsafe_get(src + i).to_uint() << 16),
      )
    }
  } else if !native_unpack_half(x, y, src, dst, n) {
    for i in 0..<n {
      y[dst + i] = Float::from_double(self.unpack(x[src + i]))
    }
  }
}
