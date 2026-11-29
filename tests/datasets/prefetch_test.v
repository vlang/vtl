module datasets_test

import sync.stdatomic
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

struct PrefetchCallCounter {
mut:
	count u64
}

fn test_empty_message_collation_error_is_reported() ! {
	dataset := vtl.from_array([f64(1), 2, 3, 4], [4, 1])!
	mut loader := datasets.new_data_loader(dataset, datasets.DataLoaderConfig{
		batch_size: 2
		shuffle:    false
	})
	loader.set_collate_fn(fn (data &vtl.Tensor[f64], labels &vtl.Tensor[f64], indices []int) !datasets.CollatedBatch[f64] {
		if indices[0] != 0 {
			return error('')
		}
		mut features := vtl.zeros[f64]([indices.len])
		for i, sample_index in indices {
			features.set_nth(i, data.get_nth(sample_index))
		}
		return datasets.CollatedBatch[f64]{ features: features }
	})

	mut prefetch := datasets.new_prefetch_loader(loader, 2)!
	first := prefetch.next()!
	assert !first.done
	assert first.batch.features.to_array() == [f64(1), 2]
	prefetch.next() or {
		assert err.msg() == ''
		return
	}
	assert false, 'an empty-message collation error must still be reported'
}

fn test_close_stops_remaining_collation() ! {
	dataset := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [6, 1])!
	mut loader := datasets.new_data_loader(dataset, datasets.DataLoaderConfig{
		batch_size: 1
		shuffle:    false
	})
	counter := &PrefetchCallCounter{}
	loader.set_collate_fn(fn [counter] (data &vtl.Tensor[f64], labels &vtl.Tensor[f64], indices []int) !datasets.CollatedBatch[f64] {
		stdatomic.add_u64(&counter.count, 1)
		return datasets.CollatedBatch[f64]{ features: data }
	})

	mut prefetch := datasets.new_prefetch_loader(loader, 1)!
	first := prefetch.next()!
	assert !first.done
	prefetch.close()
	total := stdatomic.load_u64(&counter.count)
	assert total < 6, 'close should stop collation early, got ${total} calls'
}
