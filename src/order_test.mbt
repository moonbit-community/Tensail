///|
test "top-k uses stable positions on strided axes and gathers gradients" {
  let x = @tensail.tensor([3, 9, 3, 2, 3, 8, 5, 8], [4, 2]).track()
  let (values, ids) = x.topk(2, axis=0)
  assert_eq(values.shape(), [2, 2])
  assert_eq(values.to_array(), [5, 9, 3, 8])
  assert_eq(ids.to_array(), [3, 0, 0, 2])
  let seed = @tensail.tensor([1, 2, 3, 4], [2, 2])
  assert_eq(values.backward(seed~).get(x).to_array(), [3, 2, 0, 0, 0, 4, 1, 0])
  let (low, order) = x.t().flip(-1).topk(2, largest=false)
  assert_eq(low.to_array(), [3, 3, 2, 8])
  assert_eq(order.to_array(), [1, 2, 2, 0])
  let (empty, none) = x.topk(0)
  assert_eq(none.shape(), [4, 0])
  assert_eq(empty.sum().backward().get(x).norm_value(), 0)
  assert_true(failure(() => x.topk(3)) is @tensail.InvalidArgument(_))
}

///|
test "all selection lengths agree with stable reference sorting" {
  for width in [1, 2, 3, 11, 68] {
    let data = Array::makei(width, j => ((13 * j * j + 5 * j) % 9).to_double())
    let x = @tensail.tensor(data, [1, width], dtype=F64).broadcast_to([3, width])
    for descending in [true, false] {
      let order = Array::makei(width, j => j)
      order
      .mut_view()
      .stable_sort_by((i, j) => {
        if descending {
          data[j].compare(data[i])
        } else {
          data[i].compare(data[j])
        }
      })
      let (sorted, ids) = x.sort(descending~)
      assert_eq(sorted.select(0, 1).to_array(), order.map(i => data[i]))
      assert_eq(ids.to_array(), order + order + order)
      for k in 0..<=width {
        let (_, positions) = x.topk(k, largest=descending)
        let first = order[:k].to_owned()
        assert_eq(positions.to_array(), first + first + first)
      }
    }
  }
  let x = @tensail.tensor(
    [@double.not_a_number, @double.infinity, 1, @double.not_a_number, -2],
    [5],
  )
  assert_eq(x.argsort().to_array(), [4, 2, 1, 0, 3])
  assert_eq(x.argsort(descending=true).to_array(), [0, 3, 1, 2, 4])
  assert_eq(@tensail.zeros([2, 0]).argsort().shape(), [2, 0])
}

///|
test "prefix sums support strided axes and reverse during backward" {
  let x = @tensail.arange(12).reshape([2, 3, 2]).flip(1).track()
  let y = x.cumsum(axis=1)
  assert_eq(y.to_array(), [4, 5, 6, 8, 6, 9, 10, 11, 18, 20, 24, 27])
  assert_eq(y.sum().backward().get(x).to_array(), [
    3, 3, 2, 2, 1, 1, 3, 3, 2, 2, 1, 1,
  ])
  let wide = @tensail.tensor([16777216, 1, -16777216], [3])
  assert_eq(wide.cumsum().at([-1]), 1)
  gradcheck([3.0, 2, 1, 8, 5, 4], [2, 3], t => t.t().cumsum(axis=0))
}
