//! Whether background blur and replacement (and reactions) can work ([`BackgroundState`]):
//! - `Available`: person segmentation works, and no NPU error is being retried;
//! - `Unavailable(reason)`: the engine runs without enhancement (decided at start, for the whole run);
//! - `Error(reason)`: a background mode is on and the nets failed; they are reopened with backoff, and meanwhile the
//!   whole frame is background. `Available` again once a run works, or as soon as the background is off.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackgroundState<'a> {
    Available,
    Unavailable(&'a str),
    Error(&'a str),
}
