//! A run that comes back: the in-game menu's "Restart game".
//!
//! The menu asks the title's window to close with `WM_CLOSE`, so the title's
//! own shutdown (and its save) runs; the process then ends with [`AGAIN`]
//! instead of the title's own code, and the launcher starts it again when it
//! reads that code. Started from a shell instead, the code is just the
//! process's exit status.

use std::sync::atomic::{AtomicBool, Ordering};

/// The code a run that asked to come back leaves: the launcher reads it.
pub const AGAIN: i32 = 75;

static REQUESTED: AtomicBool = AtomicBool::new(false);

/// Asks for a new run once this one ends.
pub fn request() {
    REQUESTED.store(true, Ordering::SeqCst);
}

/// Whether a new run was asked for.
pub fn requested() -> bool {
    REQUESTED.load(Ordering::SeqCst)
}

/// `code`, or [`AGAIN`] when a new run was asked for.
pub fn exit_code(code: i32) -> i32 {
    if requested() { AGAIN } else { code }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_that_asked_to_come_back_leaves_again() {
        assert_eq!(exit_code(0), 0);
        request();
        assert!(requested());
        assert_eq!(exit_code(0), AGAIN);
        assert_eq!(exit_code(3), AGAIN);
    }
}
