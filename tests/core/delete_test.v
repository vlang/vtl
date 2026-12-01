module core

import vtl

fn test_delete_single() ! {
    arr := vtl.from_1d([1, 2, 3, 4])!
    out := vtl.delete(arr, [1])!
    assert out.to_array() == [1, 3, 4]
}

fn test_delete_multiple() ! {
    arr := vtl.from_1d([1, 2, 3, 4])!
    out := vtl.delete(arr, [1, 3])!
    assert out.to_array() == [1, 3]
}

fn test_delete_negative() ! {
    arr := vtl.from_1d([1, 2, 3, 4])!
    out := vtl.delete(arr, [-1])!
    assert out.to_array() == [1, 2, 3]
}

fn test_delete_out_of_range() ! {
    arr := vtl.from_1d([1, 2, 3])!
    out := vtl.delete(arr, [10])!
    assert out.to_array() == [1, 2, 3]
}
