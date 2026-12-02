module core

import vtl

fn test_result_type_basic() ! {
    assert vtl.result_type([.int32, .float32])! == vtl.DType.float64
    assert vtl.result_type([.int8, .int16])! == vtl.DType.int16
    assert vtl.result_type([.boolean, .float32])! == vtl.DType.float32
}

fn test_result_type_single() ! {
    assert vtl.result_type([.complex128])! == vtl.DType.complex128
}
