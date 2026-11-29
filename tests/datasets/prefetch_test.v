module datasets_test

import vtl
import vtl.datasets

fn test_prefetch_preserves_batch_order() ! {
	dataset := vtl.from_array([f64(0), 1, 2, 3, 4, 5], [6, 1])!
	loader := datasets.new_data_loader(dataset, datasets.DataLoaderConfig{
		batch_size: 2
		shuffle:    false
	})
	assert loader.mini_batch_count() == 3

	mut prefetch := datasets.new_prefetch_loader(loader, 2)!
	mut seen := []f64{}
	for {
		step := prefetch.next()!
		if step.done {
			break
		}
		for value in step.batch.features.to_array() {
			seen << value
		}
	}
	assert seen == [f64(0), 1, 2, 3, 4, 5]
	assert prefetch.is_closed()
	prefetch.close()
}

fn test_prefetch_respects_bounded_capacity() ! {
	dataset := vtl.from_array([f64(1), 2, 3, 4, 5, 6, 7, 8], [8, 1])!
	loader := datasets.new_data_loader(dataset, datasets.DataLoaderConfig{
		batch_size: 2
		shuffle:    false
	})

	mut prefetch := datasets.new_prefetch_loader(loader, 1)!
	first := prefetch.next()!
	assert !first.done
	assert first.batch.features.to_array() == [f64(1), 2]
	prefetch.close()
	assert prefetch.is_closed()
}

fn test_prefetch_rejects_invalid_capacity() ! {
	dataset := vtl.from_array([f64(1)], [1, 1])!
	loader := datasets.new_data_loader(dataset, datasets.DataLoaderConfig{ batch_size: 1 })
	datasets.new_prefetch_loader(loader, 0) or {
		assert err.msg().contains('capacity must be positive')
		return
	}
	assert false, 'zero capacity should be rejected'
}

fn test_next_after_close_is_rejected() ! {
	dataset := vtl.from_array([f64(1), 2], [2, 1])!
	loader := datasets.new_data_loader(dataset, datasets.DataLoaderConfig{ batch_size: 1 })
	mut prefetch := datasets.new_prefetch_loader(loader, 1)!
	prefetch.close()
	prefetch.next() or {
		assert err.msg().contains('prefetch loader is closed')
		return
	}
	assert false, 'next after close should be rejected'
}
