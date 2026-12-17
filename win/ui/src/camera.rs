//! The preview's reader: finds the "deSpudder probe" camera (every 2 s until found), opens it in Frame Server shared
//! mode first with a normal open as the fallback, reads NV12 1920x1080 in system memory (no D3D manager) into a
//! one-slot mailbox, and stops when the UI thread calls IMFMediaSource::Shutdown (dropping `Camera`).

use despudder_ui::is_busy;
use eframe::egui;
use std::collections::VecDeque;
use std::sync::mpsc::{self, RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::*;
use windows::core::{GUID, Interface, Result};

/// Copied from win/vcam/src/proto.rs:19; Windows lists it as "<name> (Windows Virtual Camera)", so match the prefix.
const FRIENDLY_NAME: &str = "deSpudder probe";
/// MF_DEVSOURCE_ATTRIBUTE_FRAMESERVER_SHARE_MODE (mfidl.h; not in the windows crate 0.101), as vcamctl.rs.
const FRAMESERVER_SHARE_MODE: GUID = GUID::from_u128(0x44d1a9bc_2999_4238_ae43_0730ceb2ab1b);
pub const W: usize = 1920;
pub const H: usize = 1080;
/// Which open comes first: the laptop smoke (SPEC section 8, step 5) decides.
const SHARED_FIRST: bool = true;
/// A shared open that gives no frame this long falls back to a normal open (shared mode may need another app streaming).
const SHARED_WAIT: Duration = Duration::from_secs(3);
const RETRY: Duration = Duration::from_secs(2);
const STALE: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, PartialEq)]
pub enum State {
    NotFound,
    Starting,
    /// serve's busy frame: another app has the webcam.
    Busy,
    /// Opening the camera failed: another app is using it.
    Locked,
    Stale,
    Unsupported,
    Live,
}

/// The media source, so the UI thread can shut it down (MF sources are free-threaded).
struct Src(IMFMediaSource);
unsafe impl Send for Src {}

struct Shared {
    state: State,
    /// The mailbox: newest frame wins (tight NV12, `W` x `H`).
    frame: Option<Vec<u8>>,
    fps: f32,
    last: Option<Instant>,
    /// When the open source started and whether it is shared.
    opened: Option<(Instant, bool)>,
    src: Option<Src>,
    stopped: bool,
}

pub struct Camera {
    sh: Arc<Mutex<Shared>>,
    stop: Option<mpsc::Sender<()>>,
    done: mpsc::Receiver<()>,
}

impl Camera {
    pub fn start(ctx: egui::Context) -> Camera {
        let sh = Arc::new(Mutex::new(Shared {
            state: State::NotFound,
            frame: None,
            fps: 0.0,
            last: None,
            opened: None,
            src: None,
            stopped: false,
        }));
        let (stop, stop_rx) = mpsc::channel();
        let (done_tx, done) = mpsc::channel::<()>();
        let (s, c) = (sh.clone(), ctx.clone());
        std::thread::spawn(move || {
            let _done = done_tx; // dropped when the reader ends: wakes `drop`'s wait
            unsafe { reader(&s, &stop_rx, &c) };
        });
        let s = sh.clone();
        std::thread::spawn(move || watchdog(&s, &ctx));
        Camera { sh, stop: Some(stop), done }
    }

    /// The state, the newest frame (taken) and the frame rate.
    pub fn take(&self) -> (State, Option<Vec<u8>>, f32) {
        let mut s = lock(&self.sh);
        (s.state, s.frame.take(), s.fps)
    }
}

impl Drop for Camera {
    /// Pause, minimise and close: Shutdown from the UI thread ends the blocking ReadSample; join for at most 3 s.
    fn drop(&mut self) {
        drop(self.stop.take());
        {
            let mut s = lock(&self.sh);
            s.stopped = true;
            if let Some(src) = &s.src {
                let _ = unsafe { src.0.Shutdown() };
            }
        }
        let _ = self.done.recv_timeout(Duration::from_secs(3));
    }
}

fn lock(sh: &Mutex<Shared>) -> std::sync::MutexGuard<'_, Shared> {
    sh.lock().unwrap_or_else(|p| p.into_inner())
}

fn set(sh: &Mutex<Shared>, ctx: &egui::Context, state: State) {
    lock(sh).state = state;
    ctx.request_repaint();
}

/// True when the UI asked to stop (the sender is gone).
fn stopped(rx: &mpsc::Receiver<()>) -> bool {
    !matches!(rx.try_recv(), Err(TryRecvError::Empty))
}

/// Waits `RETRY`; true when stopped meanwhile.
fn wait(rx: &mpsc::Receiver<()>) -> bool {
    !matches!(rx.recv_timeout(RETRY), Err(RecvTimeoutError::Timeout))
}

/// Falls back from a shared open that gives no frames, and marks a picture that stopped coming.
fn watchdog(sh: &Mutex<Shared>, ctx: &egui::Context) {
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let mut s = lock(sh);
        if s.stopped {
            return;
        }
        if let (Some((t, true)), None, Some(src)) = (s.opened, s.last, &s.src)
            && t.elapsed() > SHARED_WAIT
        {
            let _ = unsafe { src.0.Shutdown() };
        }
        if matches!(s.state, State::Live | State::Busy) && s.last.is_some_and(|l| l.elapsed() > STALE) {
            s.state = State::Stale;
            ctx.request_repaint();
        }
    }
}

enum Fail {
    NotFound,
    Open,
    Unsupported,
}

unsafe fn reader(sh: &Mutex<Shared>, rx: &mpsc::Receiver<()>, ctx: &egui::Context) {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        if MFStartup(MF_VERSION, MFSTARTUP_FULL).is_err() {
            return;
        }
        let mut shared = SHARED_FIRST;
        while !stopped(rx) {
            let (src, rd) = match open(shared) {
                Ok(o) => o,
                Err(Fail::Open) if shared == SHARED_FIRST => {
                    shared = !shared;
                    continue;
                }
                Err(f) => {
                    set(sh, ctx, match f {
                        Fail::NotFound => State::NotFound,
                        Fail::Unsupported => State::Unsupported,
                        Fail::Open => State::Locked,
                    });
                    shared = SHARED_FIRST;
                    if wait(rx) {
                        break;
                    }
                    continue;
                }
            };
            {
                let mut s = lock(sh);
                if stopped(rx) {
                    let _ = src.Shutdown();
                    break;
                }
                if s.state != State::Live {
                    s.state = State::Starting;
                }
                (s.opened, s.last, s.src) = (Some((Instant::now(), shared)), None, Some(Src(src.clone())));
            }
            ctx.request_repaint();
            let got = read(&rd, sh, ctx);
            {
                let mut s = lock(sh);
                (s.opened, s.src) = (None, None);
            }
            let _ = src.Shutdown();
            if stopped(rx) {
                break;
            }
            if got == 0 && shared == SHARED_FIRST {
                shared = !shared;
                continue;
            }
            if got == 0 {
                set(sh, ctx, State::Locked);
            }
            shared = SHARED_FIRST;
            if wait(rx) {
                break;
            }
        }
        let _ = MFShutdown();
    }
}

/// Finds the camera and opens a source reader on it in NV12 1920x1080, full range.
unsafe fn open(shared: bool) -> std::result::Result<(IMFMediaSource, IMFSourceReader), Fail> {
    unsafe {
        let src = match find(shared) {
            Ok(Some(s)) => s,
            Ok(None) => return Err(Fail::NotFound),
            Err(_) => return Err(Fail::Open),
        };
        let shut = |f: Fail| {
            let _ = src.Shutdown();
            Err(f)
        };
        let Ok(rd) = MFCreateSourceReaderFromMediaSource(&src, None) else { return shut(Fail::Open) };
        let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
        if !shared {
            // a shared client takes the controlling app's type; a normal open sets ours
            let ty = (|| -> Result<IMFMediaType> {
                let ty = MFCreateMediaType()?;
                ty.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
                ty.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12)?;
                ty.SetUINT64(&MF_MT_FRAME_SIZE, ((W as u64) << 32) | H as u64)?;
                Ok(ty)
            })();
            if ty.and_then(|t| rd.SetCurrentMediaType(stream, None, &t)).is_err() {
                return shut(Fail::Unsupported);
            }
        }
        let Ok(t) = rd.GetCurrentMediaType(stream) else { return shut(Fail::Open) };
        let range = t.GetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE).unwrap_or(MFNominalRange_0_255.0 as u32);
        if t.GetGUID(&MF_MT_SUBTYPE).ok() != Some(MFVideoFormat_NV12)
            || t.GetUINT64(&MF_MT_FRAME_SIZE).ok() != Some(((W as u64) << 32) | H as u64)
            || range != MFNominalRange_0_255.0 as u32
        {
            return shut(Fail::Unsupported);
        }
        Ok((src, rd))
    }
}

/// The first video capture device named `FRIENDLY_NAME...`, activated (shared: Frame Server sharing mode).
unsafe fn find(shared: bool) -> Result<Option<IMFMediaSource>> {
    unsafe {
        let mut a = None;
        MFCreateAttributes(&mut a, 1)?;
        let a = a.unwrap();
        a.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
        let mut list = core::ptr::null_mut();
        let mut n = 0u32;
        MFEnumDeviceSources(&a, &mut list, &mut n)?;
        let acts = core::slice::from_raw_parts_mut(list, n as usize);
        let mut found = None;
        for act in acts.iter_mut() {
            if let Some(act) = act.take() {
                let mut p = windows::core::PWSTR::null();
                let mut len = 0u32;
                if found.is_none() && act.GetAllocatedString(&MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &mut p, &mut len).is_ok() {
                    let name = p.to_string().unwrap_or_default();
                    CoTaskMemFree(Some(p.0 as *const _));
                    if name.starts_with(FRIENDLY_NAME) {
                        found = Some(act);
                    }
                }
            }
        }
        CoTaskMemFree(Some(list as *const _));
        let Some(act) = found else { return Ok(None) };
        if shared {
            act.SetUINT32(&FRAMESERVER_SHARE_MODE, 1)?;
        }
        act.ActivateObject::<IMFMediaSource>().map(Some)
    }
}

/// Reads until the stream ends or the source is shut down; the frames it got.
unsafe fn read(rd: &IMFSourceReader, sh: &Mutex<Shared>, ctx: &egui::Context) -> usize {
    unsafe {
        let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
        let (mut got, mut times) = (0, VecDeque::new());
        loop {
            let (mut flags, mut sample) = (0u32, None);
            if rd.ReadSample(stream, 0, None, Some(&mut flags), None, Some(&mut sample)).is_err()
                || flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 | MF_SOURCE_READERF_ERROR.0) as u32 != 0
            {
                return got;
            }
            let Some(sample) = sample else { continue };
            let mut f = vec![0u8; W * H * 3 / 2];
            if copy_sample(&sample, &mut f).is_err() {
                set(sh, ctx, State::Unsupported);
                return got;
            }
            got += 1;
            let now = Instant::now();
            times.push_back(now);
            while times.front().is_some_and(|t| now - *t > Duration::from_secs(1)) {
                times.pop_front();
            }
            let busy = is_busy(&f, W, H, W);
            let mut s = lock(sh);
            (s.state, s.last, s.fps) = (if busy { State::Busy } else { State::Live }, Some(now), times.len() as f32);
            s.frame = (!busy).then_some(f);
            drop(s);
            ctx.request_repaint();
        }
    }
}

/// A sample's NV12 rows (at the buffer's pitch, chroma right after the 1080 luma rows, as vcamctl's `copy_sample`)
/// into `dst`, `W` bytes a row.
unsafe fn copy_sample(sample: &IMFSample, dst: &mut [u8]) -> Result<()> {
    unsafe {
        let buf = sample.GetBufferByIndex(0)?;
        let b2 = buf.cast::<IMF2DBuffer2>().ok();
        let (mut ptr, mut pitch, mut len) = (core::ptr::null_mut(), W as i32, 0u32);
        match &b2 {
            Some(b) => {
                let mut start = core::ptr::null_mut();
                b.Lock2DSize(MF2DBuffer_LockFlags_Read, &mut ptr, &mut pitch, &mut start, &mut len)?;
            }
            None => buf.Lock(&mut ptr, None, Some(&mut len))?,
        }
        let rows = H * 3 / 2;
        let ok = pitch >= W as i32 && len as usize >= pitch as usize * (rows - 1) + W;
        if ok {
            for r in 0..rows {
                dst[r * W..(r + 1) * W].copy_from_slice(core::slice::from_raw_parts(ptr.add(r * pitch as usize), W));
            }
        }
        match &b2 {
            Some(b) => b.Unlock2D()?,
            None => buf.Unlock()?,
        }
        if ok { Ok(()) } else { Err(windows::core::Error::from(windows::Win32::Foundation::E_UNEXPECTED)) }
    }
}
