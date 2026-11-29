module datasets

import sync.stdatomic

// PrefetchItem is one bounded-queue entry. A terminal item carries done=true;
// a failure carries is_error=true and the worker's message so it is observed in
// consumer order rather than from another thread.
struct PrefetchItem[T] {
	batch     CollatedBatch[T]
	error_msg string
	done      bool
	is_error  bool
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
	items     chan PrefetchItem[T]
	closed    bool
	cancelled u64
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
	spawn produce_batches[T](loader, prefetch.items, &prefetch.cancelled)
	return prefetch
}

// produce_batches walks batch indices in ascending order. The cancellation
// flag is checked before each collation and before each send, so close() stops
// an early consumer from paying for the rest of the epoch. Every exit path
// queues a terminal item so close() can drain a send that is already blocked.
fn produce_batches[T](loader &DataLoader[T], output chan PrefetchItem[T], cancelled &u64) {
	for i in 0 .. loader.mini_batch_count() {
		if stdatomic.load_u64(cancelled) != 0 {
			output <- PrefetchItem[T]{ done: true }
			return
		}
		batch := loader.collated_batch(i) or {
			output <- PrefetchItem[T]{ error_msg: err.msg(), is_error: true }
			output <- PrefetchItem[T]{ done: true }
			return
		}
		if stdatomic.load_u64(cancelled) != 0 {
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
	if item.is_error {
		return error(item.error_msg)
	}
	return PrefetchStep[T]{ batch: item.batch }
}

// close marks the loader closed and signals the worker to stop collating. It
// drains the bounded queue until the worker's terminal item arrives, so a send
// already in progress is released before close returns.
pub fn (mut p PrefetchLoader[T]) close() {
	if p.closed {
		return
	}
	p.closed = true
	stdatomic.store_u64(&p.cancelled, 1)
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
