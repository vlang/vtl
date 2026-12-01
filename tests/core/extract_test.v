module core

import vtl

fn test_extract_basic() ! {
    cond := vtl.from_1d([true, false, true, false])!
    arr := vtl.from_1d([1, 2, 3, 4])!
    out := vtl.extract(cond, arr)!
    assert out.to_array() == [1, 3]
}

fn test_extract_none() ! {
    cond := vtl.from_1d([false, false])!
    arr := vtl.from_1d([1, 2])!
    out := vtl.extract(cond, arr)!
    assert out.to_array() == []int{}
}

fn test_extract_all() ! {
    cond := vtl.from_1d([true, true])!
    arr := vtl.from_1d([1, 2])!
    out := vtl.extract(cond, arr)!
    assert out.to_array() == [1, 2]
}

fn test_extract_mismatched() ! {
    cond := vtl.from_1d([true])!
    arr := vtl.from_1d([1, 2])!
    if _ := vtl.extract(cond, arr) {
        assert false, 'expected error'
    }
}
