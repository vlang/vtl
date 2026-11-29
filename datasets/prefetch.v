module datasets

// PrefetchItem is one bounded-queue entry. A terminal item carries done=true;
// a failure carries the worker's message so it is observed in consumer order
// rather than from another thread.
struct PrefetchItem[T] {
	batch     CollatedBatch[T]
	error_msg string
	done      bool
}

// PrefetchStep is the consumer-facing result of one queue read.
pub struct PrefetchStep[T] {
pub:
	batch CollatedBatch[T]
	done  bool
}

// PrefetchLoader reads a DataLoader's batches through a bounded queue using a
// single producer worker. Ordering is deterministic because the worker walks
// batch indices in ascending order.
pub struct PrefetchLoader[T] {
mut:
	items  chan PrefetchItem[T]
	closed bool
}

// new_prefetch_loader starts a worker with a bounded queue of `capacity`
// batches. The default CPU path is always available; pinning and device
// transfer remain explicit caller responsibilities.
pub fn new_prefetch_loader[T](loader &DataLoader[T], capacity int) !&PrefetchLoader[T] {
	if capacity <= 0 {
		return error('datasets: prefetch capacity must be positive')
	}
	mut prefetch := &PrefetchLoader[T]{
		items: chan PrefetchItem[T]{cap: capacity}
	}
	spawn produce_batches[T](loader, prefetch.items)
	return prefetch
}

fn produce_batches[T](loader &DataLoader[T], output chan PrefetchItem[T]) {
	for i in 0 .. loader.mini_batch_count() {
		batch := loader.collated_batch(i) or {
			output <- PrefetchItem[T]{ error_msg: err.msg() }
			output <- PrefetchItem[T]{ done: true }
			return
		}
		output <- PrefetchItem[T]{ batch: batch }
	}
	output <- PrefetchItem[T]{ done: true }
}

// next returns the next batch, a done step after the final batch, or the
// worker's error at the position where it occurred.
pub fn (mut p PrefetchLoader[T]) next() !PrefetchStep[T] {
	if p.closed {
		return error('datasets: prefetch loader is closed')
	}
	item := <-p.items
	if item.done {
		p.closed = true
		return PrefetchStep[T]{ done: true }
	}
	if item.error_msg.len > 0 {
		return error(item.error_msg)
	}
	return PrefetchStep[T]{ batch: item.batch }
}

// close marks the loader closed and drains the bounded queue so the worker
// cannot remain blocked on a full channel.
pub fn (mut p PrefetchLoader[T]) close() {
	if p.closed {
		return
	}
	p.closed = true
	for {
		item := <-p.items
		if item.done {
			break
		}
	}
}

// is_closed reports whether close has been called.
pub fn (p &PrefetchLoader[T]) is_closed() bool {
	return p.closed
}
