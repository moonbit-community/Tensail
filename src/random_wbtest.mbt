///|
test "Philox4x32-10 reference words including high halves and wraparound" {
  // Random123 tests/kat_vectors, philox4x32 10.
  assert_eq(
    RandomKey(0UL).block(0U, 0U),
    (0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U),
  )
  assert_eq(
    RandomKey(0xffffffffffffffffUL, counter=0xffffffffffffffffUL).block(
      0xffffffffU, 0xffffffffU,
    ),
    (0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU),
  )
  assert_eq(
    RandomKey(0x299f31d0a4093822UL, counter=0x0370734413198a2eUL).block(
      0x85a308d3U, 0x243f6a88U,
    ),
    (0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U),
  )
}
