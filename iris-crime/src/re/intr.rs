//! The interface buffer's empty, full and idle conditions, on CRIME's inputs
//! 25 to 27; CRIME latches 22 to 24 from them (CRIME 1.5 spec).

use std::sync::atomic::{fence, AtomicU32, AtomicU8, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock};

use super::{Engine, IB_CONTROL, IB_HW_DEPTH};
use crate::irq::{InterruptController, IrqLine};
use crate::ram::Ram;

const EMPTY: u8 = 1;
const FULL: u8 = 2;
const IDLE: u8 = 4;
const UNKNOWN: u8 = 0xff;

#[derive(Default)]
pub(super) struct Conditions {
    lines: OnceLock<[IrqLine; 3]>,
    /// The control word as the CPU wrote it; nothing is raised while it is 0.
    pub(super) ctl: AtomicU32,
    /// What CRIME was last told, and the lock that orders the telling.
    reported: AtomicU8,
    /// Lock order: this, then CRIME's, which drives IP2 and never calls back.
    emit: Mutex<()>,
}

impl Conditions {
    /// The next report tells CRIME all three again (a loaded snapshot).
    pub(super) fn forget(&self) {
        self.reported.store(UNKNOWN, SeqCst);
    }
}

impl<M: Ram> Engine<M> {
    /// Wire the three conditions into CRIME.
    pub fn connect_irq(&self, crime: Arc<dyn InterruptController>) {
        let _ = self.intr.lines.set(std::array::from_fn(|n| IrqLine::new(crime.clone(), 25 + n as u32)));
    }

    /// A cold reset, with CRIME's inputs: nothing told, and nothing raised
    /// until the control word is written again (inferred, as at power on).
    pub fn reset_irq(&self) {
        // A control write still queued would put the old word back.
        if !self.drain(std::time::Duration::from_secs(2)) {
            eprintln!("crime-re: reset with {} writes still queued", self.ib.len());
        }
        self.regs.lock().unwrap()[(IB_CONTROL / 4) as usize] = 0;
        let _order = self.intr.emit.lock().unwrap();
        self.intr.ctl.store(0, SeqCst);
        self.intr.reported.store(0, SeqCst);
    }

    /// The level the status word shows (see `read_reg_now`).
    pub(super) fn ib_level_shown(&self) -> u32 {
        let n = self.ib.len();
        if n < IB_HW_DEPTH { n as u32 } else { 1 }
    }

    /// The thresholds' bits and the compare sense of empty are inferred; so is
    /// idle covering the MTE.
    fn conditions(&self) -> u8 {
        let ctl = self.intr.ctl.load(SeqCst);
        if ctl == 0 {
            return 0;
        }
        let idle = self.idle();
        let level = if idle { 0 } else { self.ib_level_shown() };
        let mut c = if idle { IDLE } else { 0 };
        if level <= (ctl >> 14) & 0x7f {
            c |= EMPTY;
        }
        if level > (ctl >> 21) & 0x7f {
            c |= FULL;
        }
        c
    }

    /// Tell CRIME what has changed. Called by the CPU's side after a write and
    /// by the engine's as it drains, never per pixel.
    pub(super) fn report_irq(&self) {
        let Some(lines) = self.intr.lines.get() else { return };
        // Looked at again after telling: the other side may have moved on.
        while self.conditions() != self.intr.reported.load(SeqCst) {
            let _order = self.intr.emit.lock().unwrap();
            let (now, was) = (self.conditions(), self.intr.reported.load(SeqCst));
            let changed = if was == UNKNOWN { 7 } else { now ^ was };
            for (n, line) in lines.iter().enumerate() {
                if changed >> n & 1 != 0 {
                    line.set(now >> n & 1 != 0);
                }
            }
            self.intr.reported.store(now, SeqCst);
            fence(SeqCst);
        }
    }
}
