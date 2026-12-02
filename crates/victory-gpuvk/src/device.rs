#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, HRESULT, Iid, Object, Table, This};

const IID: Iid = object::guid(
    0x189819f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);

static DEVICE: Object = Object::new(&FUNCTIONS);

pub(crate) fn device() -> This {
    &DEVICE
}

pub(crate) fn is_device(iid: *const Iid) -> bool {
    object::is(iid, &[IID])
}

extern "system" fn query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = if is_device(iid) {
        Some(this)
    } else if object::is(iid, &crate::dxgi::DEVICE_IIDS) {
        Some(crate::dxgi::device())
    } else {
        None
    };
    object::answer(object::DEVICE, iid, found, out)
}

static FUNCTIONS: Table<7> = {
    let mut functions = object::missing_table::<{ object::DEVICE }, 7>();
    functions[0] = query_interface as *const ();
    Table(functions)
};
