module core

import vtl

fn test_place_basic() ! {
    mut arr := vtl.from_1d([1, 2, 3, 4])!
    mask := vtl.from_1d([true, false, true, true])!
    values := vtl.from_1d([9, 8])!
    vtl.place(mut arr, mask, values)!
    assert arr.to_array() == [9, 2, 8, 9]
}

fn test_place_empty_values() ! {
    mut arr := vtl.from_1d([1, 2])!
    mask := vtl.from_1d([false, false])!
    values := vtl.from_1d([]int{})!
    vtl.place(mut arr, mask, values)!
    assert arr.to_array() == [1, 2]
}
