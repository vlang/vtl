module core

import vtl

fn test_diag_indices() ! {
    rows, cols := vtl.diag_indices(3)!
    assert rows.to_array() == [0, 1, 2]
    assert cols.to_array() == [0, 1, 2]
}

fn test_diag_indices_from() ! {
    rows, cols := vtl.diag_indices_from([2, 2])!
    assert rows.to_array() == [0, 1]
    assert cols.to_array() == [0, 1]
}

fn test_diag_indices_from_invalid() ! {
    if _, _ := vtl.diag_indices_from([2, 3]) {
        assert false, 'expected error'
    }
}
