module npz

import os
import math.complex as vcomplex
import vtl

fn test_npz_round_trip_named_arrays_and_member_listing() ! {
	path := os.join_path(os.temp_dir(), 'vtl_npz_round_trip.npz')
	defer {
		os.rm(path) or {}
	}
	arrays := {
		'weights': vtl.from_array[f64]([1.5, -2.0, 3.25, 4.5], [2, 2])!
		'bias':    vtl.from_1d[f64]([0.25, -0.5])!
	}
	write(path, arrays)!
	assert members(path)! == ['bias', 'weights']
	weights := read[f64](path, 'weights')!
	bias := read[f64](path, 'bias.npy')!
	assert weights.shape == [2, 2]
	assert weights.to_array() == [1.5, -2.0, 3.25, 4.5]
	assert bias.to_array() == [0.25, -0.5]
}

fn test_npz_reads_numpy_compressed_archive_with_mixed_dtypes() ! {
	path := os.join_path(os.dir(@FILE), 'testdata', 'numpy_compressed.npz')
	weights := read[f64](path, 'weights')!
	labels := read[i32](path, 'labels')!
	mask := read[bool](path, 'mask')!
	assert weights.shape == [2, 2]
	assert weights.to_array() == [1.5, -2.0, 3.25, 4.5]
	assert labels.to_array() == [i32(2), 0, 1]
	assert mask.to_array() == [true, false]
}

fn test_npz_write_compressed_and_write_arrays_compressed() ! {
	path1 := os.join_path(os.temp_dir(), 'vtl_npz_compressed_round_trip.npz')
	path2 := os.join_path(os.temp_dir(), 'vtl_npz_compressed_mixed.npz')
	defer {
		os.rm(path1) or {}
		os.rm(path2) or {}
	}
	write_compressed(path1, {
		'weights': vtl.from_array[f64]([1.5, -2.0, 3.25, 4.5], [2, 2])!
		'bias':    vtl.from_1d[f64]([0.25, -0.5])!
	})!
	assert members(path1)! == ['bias', 'weights']
	assert read[f64](path1, 'weights')!.to_array() == [1.5, -2.0, 3.25, 4.5]
	assert read[f64](path1, 'bias')!.to_array() == [0.25, -0.5]

	write_arrays_compressed(path2, {
		'weights': array[f64](vtl.from_array[f64]([1.5, -2.0], [2])!)
		'labels':  array[i32](vtl.from_1d[i32]([2, 0, 1])!)
		'mask':    array[bool](vtl.from_1d[bool]([true, false])!)
	})!
	assert members(path2)! == ['labels', 'mask', 'weights']
	assert read[f64](path2, 'weights')!.to_array() == [1.5, -2.0]
	assert read[i32](path2, 'labels')!.to_array() == [i32(2), 0, 1]
	assert read[bool](path2, 'mask')!.to_array() == [true, false]
}

fn test_npz_writes_and_reads_mixed_dtypes() ! {
	path := os.join_path(os.temp_dir(), 'vtl_npz_mixed_round_trip.npz')
	defer {
		os.rm(path) or {}
	}
	arrays := {
		'weights': array[f64](vtl.from_array[f64]([1.5, -2.0], [2])!)
		'labels':  array[i32](vtl.from_1d[i32]([2, 0, 1])!)
		'mask':    array[bool](vtl.from_1d[bool]([true, false])!)
	}
	write_arrays(path, arrays)!
	assert members(path)! == ['labels', 'mask', 'weights']
	assert read[f64](path, 'weights')!.to_array() == [1.5, -2.0]
	assert read[i32](path, 'labels')!.to_array() == [i32(2), 0, 1]
	assert read[bool](path, 'mask')!.to_array() == [true, false]
}

fn test_npz_writes_and_reads_complex128_arrays() ! {
	path := os.join_path(os.temp_dir(), 'vtl_npz_complex128_round_trip.npz')
	defer {
		os.rm(path) or {}
	}
	values := [vcomplex.Complex{ re: 1.5, im: -2.25 }, vcomplex.Complex{ re: -3.0, im: 4.75 }]
	write_arrays(path, {
		'spectrum': array[vcomplex.Complex](vtl.from_1d[vcomplex.Complex](values)!)
	})!
	loaded := read[vcomplex.Complex](path, 'spectrum')!
	assert loaded.dtype() == .complex128
	assert loaded.to_array() == values
}

fn test_npz_rejects_missing_members_and_path_names() {
	path := os.join_path(os.temp_dir(), 'vtl_npz_reject_names.npz')
	defer {
		os.rm(path) or {}
	}
	write(path, {
		'values': vtl.from_1d[f64]([1.0, 2.0])!
	}) or { panic(err) }
	if _ := read[f64](path, 'missing') {
		assert false, 'read must reject a missing member'
	}
	if _ := read[f64](path, '../outside') {
		assert false, 'read must reject path traversal names'
	}
	if _ := write(path, {
		'folder/array': vtl.from_1d[f64]([3.0])!
	}) {
		assert false, 'write must reject member paths'
	}
	if _ := write_arrays(path, {
		'values':     array[f64](vtl.from_1d[f64]([3.0])!)
		'values.npy': array[i32](vtl.from_1d[i32]([4])!)
	}) {
		assert false, 'write_arrays must reject duplicate normalized names'
	}
}
