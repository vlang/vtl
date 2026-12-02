module core

import vtl

fn test_lexsort_single_key() ! {
    key := vtl.from_1d([3, 1, 2])!
    out := vtl.lexsort([key])!
    assert out.to_array() == [1, 2, 0]
}

fn test_lexsort_two_keys() ! {
    first := vtl.from_1d([1, 0, 0, 1])!
    second := vtl.from_1d([2, 1, 0, 0])!
    out := vtl.lexsort([first, second])!
    // primary second: [0,0,1,2] -> indices [2,3,1,0]
    assert out.to_array() == [2, 3, 1, 0]
}

fn test_lexsort_empty() ! {
    out := vtl.lexsort([]&vtl.Tensor[int]{})!
    assert out.to_array() == []int{}
}
