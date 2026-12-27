///|
test "diagonals are strided views with a scatter adjoint" {
  let x = @tensail.arange(24).reshape([2, 3, 4]).track()
  let y = x.diagonal(offset=1)
  assert_eq(y.shape(), [2, 3])
  assert_eq(y.to_array(), [1, 6, 11, 13, 18, 23])
  assert_true(y.shares_storage(x))
  assert_eq(x.trace().to_array(), [15, 51])
  assert_eq(x.diagonal(offset=-1).to_array(), [4, 9, 16, 21])
  assert_eq(x.diagonal(offset=@int.MIN_VALUE).shape(), [2, 0])
  assert_eq(x.diagonal(axis1=0, axis2=1).to_array(), [
    0, 16, 1, 17, 2, 18, 3, 19,
  ])
  assert_eq(x.t().diagonal(offset=-1).to_array(), y.to_array())
  assert_eq(
    y.diag_embed(offset=-2).diagonal(offset=-2).to_array(),
    y.to_array(),
  )
  let g = y.sum().backward().get(x)
  assert_eq(g.sum().item(), 6)
  assert_eq(g.diagonal(offset=1).sum().item(), 6)
  let data = Array::makei(12, i => i.to_double() / 10.0)
  gradcheck(data, [2, 2, 3], t => {
    t.flip(0).diagonal(axis1=-3, axis2=2).diag_embed(offset=-1)
  })
  let lower = x.tril(diagonal=-1)
  let upper = x.triu()
  assert_eq(lower.add(upper).to_array(), x.to_array())
  assert_eq(upper.sum().backward().get(x).sum().item(), 18)
  assert_eq(x.triu(diagonal=@int.MIN_VALUE).to_array(), x.to_array())
  assert_true(
    failure(() => x.diag_embed(offset=@int.MAX_VALUE)) is @tensail.ShapeError(_),
  )
}

///|
test "einsum lowers batched attention, outer products, traces and scalar expressions" {
  let q = @tensail.arange(24).reshape([2, 2, 3, 2])
  let k = @tensail.arange(16).reshape([2, 4, 2])
  let scores = @tensail.einsum("bhqd,hkd->bhqk", [q, k])
  assert_eq(scores.shape(), [2, 2, 3, 4])
  assert_eq(scores.to_array(), q.matmul(k.t()).to_array())
  let ellipsis = @tensail.einsum("...ij, ...kj -> ...ik", [q, k])
  assert_eq(ellipsis.to_array(), scores.to_array())
  assert_eq(@tensail.einsum("...ji", [q]).to_array(), q.t().to_array())
  assert_eq(
    @tensail.einsum("...ii->...", [q.narrow(2, 0, 2)]).to_array(),
    q.narrow(2, 0, 2).trace().to_array(),
  )
  let cube = @tensail.arange(27).reshape([3, 3, 3])
  assert_eq(@tensail.einsum("iii->i", [cube]).to_array(), [0, 13, 26])
  assert_eq(@tensail.einsum("iii", [cube]).item(), 39)
  let v = @tensail.tensor([2, 3], [2])
  let z = @tensail.tensor([4, 5, 6], [3])
  assert_eq(@tensail.einsum("i,j", [v, z]).to_array(), [8, 10, 12, 12, 15, 18])
  assert_eq(@tensail.einsum(",i->i", [@tensail.scalar(3), v]).to_array(), [6, 9])
  assert_eq(@tensail.einsum("->", [@tensail.scalar(5)]).item(), 5)
  assert_eq(
    @tensail.einsum("...i->i", [q]).to_array(),
    q.sum_axes([0, 1, 2]).to_array(),
  )
  let empty = @tensail.zeros([3, 0])
  assert_eq(
    @tensail.einsum("ij,jk->ik", [empty, empty.t()]).to_array(),
    Array::make(9, 0.0),
  )
}

///|
test "contraction order, broadcasting and gradients" {
  let x = @tensail.arange(24, dtype=F64).reshape([2, 3, 4])
  let y = @tensail.arange(40, dtype=F64).reshape([4, 5, 2])
  let result = x.tensordot(y, [0, -1], [-1, 0])
  let expected = x
    .transpose(0, 1)
    .reshape([3, 8])
    .matmul(y.permute([2, 0, 1]).reshape([8, 5]))
  assert_eq(result.shape(), [3, 5])
  assert_eq(result.to_array(), expected.to_array())
  assert_eq(
    @tensail.einsum("abc,cda->bd", [x, y]).to_array(),
    expected.to_array(),
  )
  let z = @tensail.linspace(-0.1, 0.5, 10, dtype=F64).reshape([5, 2])
  let chain = @tensail.einsum("abc,cda,de->eb", [x, y, z])
  assert_close(chain, expected.matmul(z).t().to_array())
  let data = Array::makei(8, i => i.to_double() / 8.0)
  let b = @tensail.linspace(0.1, 0.5, 6, dtype=F64).reshape([1, 2, 3])
  gradcheck(data, [2, 2, 2], a => @tensail.einsum("...ij,...jk->...ki", [a, b]))
  gradcheck(data, [2, 2, 2], a => {
    @tensail.einsum("iij,jik,k->i", [a, a, a.select(0, 0).select(0, 1)])
  })
  let x1 = @tensail.ones([1, 2], dtype=F64)
  gradcheck(data, [2, 4], a => @tensail.einsum("ab,ca->ba", [a, x1]))
  gradcheck(data, [2, 4], a => @tensail.einsum("ab,ba->", [a, x1]))
}

///|
test "contractions report malformed equations and incompatible axes" {
  let x = @tensail.ones([2, 3])
  for
    eq in [
      "i", "i..j", "i...j...", "ij->ii", "ij->k", "i1", "ii", "ij->i->j", "->",
    ] {
    assert_true(
      failure(() => @tensail.einsum(eq, [x]))
      is (@tensail.InvalidArgument(_) | @tensail.ShapeError(_)),
    )
  }
  assert_true(
    failure(() => @tensail.einsum("ij,jk", [x, x])) is @tensail.ShapeError(_),
  )
  assert_true(
    failure(() => x.tensordot(x, [0, 0], [0, 1])) is @tensail.ShapeError(_),
  )
  assert_true(failure(() => x.tensordot(x, [0], [1])) is @tensail.ShapeError(_))
}
