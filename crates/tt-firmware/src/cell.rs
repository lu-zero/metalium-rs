//! [`LocalCell`]: a global of one core's own.

use core::cell::UnsafeCell;

/// A global of an image: what a `static mut` is, with the accesses that cannot alias safe to write.
/// It is `T` itself in memory, so `sym` and `#[link_section]` see the plain value.
///
/// [`get`](Self::get) and [`set`](Self::set) copy the value whole and run no other code meanwhile,
/// so no reference to it ever leaves them. [`with`](Self::with) lends a reference, and is `unsafe`
/// because nothing checks that its closure stays away from the cell: a flag that did would cost
/// every access a load and a branch.
#[repr(transparent)]
pub struct LocalCell<T>(UnsafeCell<T>);

// SAFETY: `Sync` promises that sharing `&LocalCell` between threads is sound, and an image has one
// thread: it runs on one baby core, its statics are in its own `.bss` or that core's own local data
// RAM, which no other image names, and no image installs an interrupt handler, so nothing runs
// between two instructions of an access. An image that enabled interrupts would break this. `T`
// needs no `Send`: there is no second thread for a value to move to. Being alone does not stop code
// from re-entering a cell it is already using; `get` and `set` leave no room for it, and `with`
// makes it the caller's to rule out.
unsafe impl<T> Sync for LocalCell<T> {}

impl<T> LocalCell<T> {
    pub const fn new(value: T) -> Self {
        Self(UnsafeCell::new(value))
    }

    /// Run `f` on the value in place, for one too large to copy out and back.
    ///
    /// # Safety
    ///
    /// Until `f` returns, nothing may reach this cell but through `f`'s argument: no `get`, `set`
    /// or `with` on it in `f` or in anything `f` calls, function pointers included.
    #[inline(always)]
    pub unsafe fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        // SAFETY: valid and aligned, being the cell's own; unaliased, as the caller promises and
        // `Sync` above argues.
        f(unsafe { &mut *self.0.get() })
    }
}

impl<T: Copy> LocalCell<T> {
    #[inline(always)]
    pub fn get(&self) -> T {
        // SAFETY: valid, aligned and initialized, being the cell's own. A `&mut` to it exists only
        // inside `with`, whose caller promised not to come here.
        unsafe { *self.0.get() }
    }

    #[inline(always)]
    pub fn set(&self, value: T) {
        // SAFETY: as `get`; `T: Copy` has no destructor to run on the old value.
        unsafe { *self.0.get() = value }
    }
}
