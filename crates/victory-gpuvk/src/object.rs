#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU32, Ordering};

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub(crate) const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub(crate) const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub(crate) const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub(crate) const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub(crate) const NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;
pub(crate) const MORE_DATA: HRESULT = 0x887A_0003_u32 as i32;

pub type Iid = [u8; 16];

pub const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Iid {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

pub(crate) const IUNKNOWN: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

pub(crate) const DEVICE: usize = 0;
pub(crate) const DXGI_DEVICE: usize = 1;
pub(crate) const ADAPTER: usize = 2;
pub(crate) const FACTORY: usize = 3;
pub(crate) const OUTPUT: usize = 4;

#[repr(C)]
pub struct Object {
    functions: *const *const (),
    bits: u32,
    refs: AtomicU32,
}

unsafe impl Sync for Object {}

impl Object {
    pub(crate) const fn new<const N: usize>(table: &'static Table<N>) -> Self {
        Self {
            functions: table.0.as_ptr(),
            bits: 0,
            refs: AtomicU32::new(0),
        }
    }
}

pub(crate) type This = *const Object;

#[repr(transparent)]
pub(crate) struct Table<const N: usize>(pub [*const (); N]);

unsafe impl<const N: usize> Sync for Table<N> {}

pub(crate) extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: all callers pass a pointer to one of our static objects.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(crate) extern "system" fn release(this: This) -> u32 {
    // SAFETY: all callers pass a pointer to one of our static objects.
    let refs = &unsafe { &*this }.refs;
    let _ = refs.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    refs.load(Ordering::Relaxed)
}

pub(crate) fn answer(
    _kind: usize,
    iid: *const Iid,
    found: Option<This>,
    out: *mut This,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if let Some(object) = found {
        add_ref(object);
        // SAFETY: the caller provided a non-null output slot.
        unsafe { out.write(object) };
        S_OK
    } else {
        let _ = iid;
        // SAFETY: the caller provided a non-null output slot.
        unsafe { out.write(std::ptr::null()) };
        E_NOINTERFACE
    }
}

pub(crate) fn is(iid: *const Iid, known: &[Iid]) -> bool {
    // SAFETY: COM callers provide a readable interface id; null is tolerated.
    unsafe { iid.as_ref() }.is_some_and(|id| *id == IUNKNOWN || known.contains(id))
}

extern "system" fn missing<const KIND: usize, const SLOT: usize>() -> HRESULT {
    let _ = (KIND, SLOT);
    E_NOTIMPL
}

macro_rules! missing_slots {
    ($kind:ident; $($slot:literal)*) => {
        [$(missing::<$kind, $slot> as *const ()),*]
    };
}

pub(crate) const fn missing_table<const KIND: usize, const N: usize>() -> [*const (); N] {
    let all = missing_slots!(KIND; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    assert!(N <= all.len());
    let mut table = [std::ptr::null(); N];
    let mut index = 0;
    while index < N {
        table[index] = all[index];
        index += 1;
    }
    table[1] = add_ref as *const ();
    table[2] = release as *const ();
    table
}

#[cfg(test)]
pub(crate) fn slot<F: Copy>(object: This, offset: usize) -> F {
    // SAFETY: tests pass our object and a valid vtable offset.
    let function = unsafe { *(*object).functions.add(offset / 8) };
    // SAFETY: each call site uses the signature for that slot.
    unsafe { std::mem::transmute_copy(&function) }
}
