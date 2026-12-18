//! Mac, tests only: what the lowering decided for a compute program about
//! the console's wave (plain 32-lane lowering, the console's wave size, or
//! halves), kept for the scan of a folder of containers
//! (`emit::scan_tests`): which programs pay for the wave emulation, and
//! why.

use std::cell::{Cell, RefCell};

/// What [`super::Lower::new`] decided for one lowering of a compute program.
#[derive(Debug, Clone, Default)]
pub(crate) struct Wave {
    pub wave64: bool,
    pub threads: [u32; 3],
    pub lds_dwords: u32,
    /// Why the program needs the console's lanes (`lanes_why`).
    pub lanes: Option<&'static str>,
    /// One console wave holds the group, and its LDS is ordered by barriers
    /// the lowering adds (or needs none).
    pub one_wave: bool,
    pub synced: bool,
    /// A lockstep plan orders it.
    pub lockstep: bool,
    /// The console's wave size is asked of the host (`WaveSize`).
    pub needs_wave: bool,
    /// It runs as two host waves a console wave.
    pub halves: bool,
    pub refused: Option<&'static str>,
    /// Group barriers the lowering adds for LDS or UAV order.
    pub split_barriers: usize,
    /// UAV loads after another lane's store: barriers that would order
    /// them, sites none can (`uav_order`).
    pub uav_order: Option<[u32; 2]>,
    /// Hand-overs across the halves made (`exchange`), and of single lanes.
    pub exchanges: u32,
    pub lane_exchanges: u32,
    /// Reads of title memory through the page table.
    pub memory: bool,
}

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    /// The decision of the lowering being made.
    static NOW: RefCell<Option<Wave>> = const { RefCell::new(None) };
    /// Finished lowerings by the hash of their container.
    static DONE: RefCell<Vec<(u64, Wave)>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn arm(on: bool) {
    ARMED.set(on);
    NOW.with(|n| *n.borrow_mut() = None);
    DONE.with(|d| d.borrow_mut().clear());
}

pub(crate) fn armed() -> bool {
    ARMED.get()
}

pub(super) fn decided(w: Wave) {
    if armed() {
        NOW.with(|n| *n.borrow_mut() = Some(w));
    }
}

/// The lowering whose decision was noted last ended with container `dxil`.
pub(super) fn finished(dxil: &[u8], fill: impl FnOnce(&mut Wave)) {
    if !armed() {
        return;
    }
    if let Some(mut w) = NOW.with(|n| n.borrow_mut().take()) {
        fill(&mut w);
        DONE.with(|d| d.borrow_mut().push((fnv(dxil), w)));
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// The decision behind the container `dxil`, if this thread lowered it
/// since [`arm`] or the last call (which forgets the others).
pub(crate) fn take(dxil: &[u8]) -> Option<Wave> {
    let done = DONE.with(|d| std::mem::take(&mut *d.borrow_mut()));
    let h = fnv(dxil);
    done.into_iter().rev().find(|d| d.0 == h).map(|d| d.1)
}
