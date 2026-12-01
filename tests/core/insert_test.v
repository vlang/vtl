module core

import vtl

fn test_insert_middle() ! {
    arr := vtl.from_1d([1, 2, 3])!
    vals := vtl.from_1d([9])!
    out := vtl.insert(arr, 1, vals)!
    assert out.to_array() == [1, 9, 2, 3]
}

fn test_insert_end() ! {
    arr := vtl.from_1d([1, 2])!
    vals := vtl.from_1d([3, 4])!
    out := vtl.insert(arr, 2, vals)!
    assert out.to_array() == [1, 2, 3, 4]
}

fn test_insert_negative() ! {
    arr := vtl.from_1d([1, 2, 3])!
    vals := vtl.from_1d([9])!
    out := vtl.insert(arr, -1, vals)!
    assert out.to_array() == [1, 2, 9, 3]
}

fn test_insert_empty() ! {
    arr := vtl.from_1d([]int{})!
    vals := vtl.from_1d([1, 2])!
    out := vtl.insert(arr, 0, vals)!
    assert out.to_array() == [1, 2]
}
