//! deSpudder.exe: a second client of the "deSpudder probe" camera (the preview) and an editor of
//! `%APPDATA%\deSpudder\settings.txt`. It never starts serve, never opens the webcam, never saves or sends a frame.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(not(windows))]
fn main() {
    eprintln!("deSpudder.exe runs on Windows only");
    std::process::exit(1);
}

#[cfg(windows)]
mod camera;
#[cfg(windows)]
mod preview;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
fn main() -> eframe::Result {
    use windows::Win32::System::ErrorReporting::{WER_FAULT_REPORTING_FLAG_NOHEAP, WerSetFlags};
    // a crash report then carries no heap (no frame in it); stacks may still go
    let _ = unsafe { WerSetFlags(WER_FAULT_REPORTING_FLAG_NOHEAP) };
    // a GUI program has no console: a panic's message goes to ui.log, so an unexpected close can be told from a normal one
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        log_line(&format!("panic: {i}"));
        default_hook(i);
    }));
    // one copy: two would be two preview clients and two writers of settings.txt
    use windows::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows::Win32::UI::WindowsAndMessaging::{MB_ICONINFORMATION, MessageBoxW};
    // a relaunch while the last window is still closing (its reader join takes up to 3 s) waits for it
    let t = std::time::Instant::now();
    let _guard = loop {
        let m = unsafe { windows::Win32::System::Threading::CreateMutexW(None, false, windows::core::w!("Local\\deSpudder-ui")) };
        if unsafe { GetLastError() } != ERROR_ALREADY_EXISTS {
            break m;
        }
        if let Ok(h) = m {
            let _ = unsafe { windows::Win32::Foundation::CloseHandle(h) };
        }
        if t.elapsed() > std::time::Duration::from_secs(3) {
            unsafe { MessageBoxW(None, windows::core::w!("deSpudder is already open."), windows::core::w!("deSpudder"), MB_ICONINFORMATION) };
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    };
    let mut opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("deSpudder")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([960.0, 600.0])
            // the title bar's and taskbar's icon (the exe's own comes from build.rs)
            .with_icon(eframe::egui::IconData { rgba: include_bytes!("../assets/icon64.rgba").to_vec(), width: 64, height: 64 }),
        ..Default::default()
    };
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut opts.wgpu_options.wgpu_setup {
        c.power_preference = eframe::wgpu::PowerPreference::LowPower;
    }
    log_line(concat!("start ", env!("CARGO_PKG_VERSION")));
    let r = eframe::run_native("deSpudder", opts, Box::new(|cc| Ok(Box::new(app::App::new(cc)))));
    log_line(&format!("run ended: {r:?}"));
    if let Err(e) = &r {
        // a release build has no console: say why it did not open
        use windows::Win32::UI::WindowsAndMessaging::MB_ICONERROR;
        let text = windows::core::HSTRING::from(format!("deSpudder could not open its window: {e}"));
        unsafe { MessageBoxW(None, &text, windows::core::w!("deSpudder"), MB_ICONERROR) };
    }
    r
}

#[cfg(windows)]
/// Appends one line (time, then `text`) to %LOCALAPPDATA%\deSpudder\ui.log; text only, never a picture.
fn log_line(text: &str) {
    use std::io::Write;
    let Some(dir) = std::env::var_os("LOCALAPPDATA").map(|d| std::path::PathBuf::from(d).join("deSpudder")) else { return };
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    // shortcut: cleared at 1 MB rather than rotated; enough for chasing a lost write or an exit
    if std::fs::metadata(dir.join("ui.log")).is_ok_and(|m| m.len() > 1 << 20) {
        let _ = std::fs::remove_file(dir.join("ui.log"));
    }
    let _ = std::fs::create_dir_all(&dir)
        .and_then(|_| std::fs::OpenOptions::new().create(true).append(true).open(dir.join("ui.log")))
        .and_then(|mut f| writeln!(f, "{t} {text}"));
}

#[cfg(windows)]
mod app {
    use crate::camera::{Camera, State};
    use crate::{preview, watch};
    use clearvideo::settings::Settings;
    use clearvideo::snap::{set_keys, snap_request_with_ref, write_atomic};
    use despudder_ui::*;
    use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, RichText, Stroke, TextStyle, Theme, Vec2};
    use eframe::egui_wgpu;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant, SystemTime};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE, WDA_NONE};

    const NOT_FOUND: &str =
        "deSpudder isn't running. It starts when you sign in; to start it now run `schtasks /run /tn deSpudder`.";

    fn rgb(c: [u8; 3]) -> Color32 {
        Color32::from_rgb(c[0], c[1], c[2])
    }

    /// `%APPDATA%\deSpudder`: the live settings and the files the live tools hand over (vcamctl's `app_file`).
    fn app_dir() -> Option<PathBuf> {
        std::env::var_os("APPDATA").map(|a| Path::new(&a).join("deSpudder"))
    }

    /// Text and mtime of a file; None if it cannot be read.
    fn read_stamped(p: &Path) -> Option<(String, SystemTime)> {
        Some((std::fs::read_to_string(p).ok()?, std::fs::metadata(p).and_then(|m| m.modified()).ok()?))
    }

    /// The presets: `%APPDATA%\deSpudder\presets`, then `win\presets` or `presets` above the exe, then above the
    /// working folder (vcamctl's `find_preset` order).
    fn presets() -> Vec<(String, PathBuf)> {
        let mut dirs: Vec<PathBuf> = app_dir().map(|d| d.join("presets")).into_iter().collect();
        for start in [std::env::current_exe().ok(), std::env::current_dir().ok()].into_iter().flatten() {
            dirs.extend(start.ancestors().flat_map(|a| [a.join("win").join("presets"), a.join("presets")]).filter(|d| d.is_dir()));
        }
        let mut out: Vec<(String, PathBuf)> = vec![];
        for d in dirs {
            let mut here: Vec<(String, PathBuf)> = std::fs::read_dir(&d)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "txt"))
                .filter_map(|p| Some((p.file_stem()?.to_string_lossy().to_string(), p)))
                .filter(|(n, _)| !out.iter().any(|(m, _)| m == n))
                .collect();
            here.sort();
            out.extend(here);
        }
        out
    }

    /// `%USERPROFILE%\Projects\deSpudder\recordings\<parts>`.
    fn recordings(parts: &[&str]) -> Option<PathBuf> {
        let home = std::env::var_os("USERPROFILE")?;
        Some(["Projects", "deSpudder", "recordings"].iter().chain(parts).fold(PathBuf::from(home), |p, c| p.join(c)))
    }

    /// The stock camera's reference take (`mftool record 90 stock` on the laptop, once): serve shows its last frame.
    fn stock_take() -> Option<PathBuf> {
        recordings(&["stock.nv12"]).filter(|p| p.is_file())
    }

    /// A snap of the live settings (vcamctl's `snap`), with the stock take as a last panel when given: the stale
    /// result removed, the request written, the result taken once it has an `image` or `error` line, the image
    /// opened in Explorer; the request removed after 15 s. serve reads the take; the app reads no frame.
    fn snap(dir: &Path, stock: Option<&Path>) -> String {
        let Some(out) = recordings(&["private", "snaps"]) else { return "No USERPROFILE".into() };
        let (rq, rs) = (dir.join("snap-request.txt"), dir.join("snap-result.txt"));
        let _ = std::fs::remove_file(&rs);
        let stock = stock.map(|p| p.display().to_string());
        let req = snap_request_with_ref(&out.display().to_string(), &[("live", "live")], stock.as_deref().map(|p| ("stock", p)));
        if let Err(e) = write_atomic(&rq, &req) {
            return format!("Snap: {}: {e}", rq.display());
        }
        let t = Instant::now();
        loop {
            let text = std::fs::read_to_string(&rs).unwrap_or_default();
            // serve's reason when the stock panel could not be shown (a missing or odd-sized take)
            let stock_note: String = text.lines().filter_map(|l| l.strip_prefix("numbers\tstock\t")).map(|n| format!("; stock {n}")).collect();
            for l in text.lines() {
                match l.splitn(2, '\t').collect::<Vec<_>>()[..] {
                    ["error", e] => return format!("Snap failed in deSpudder: {e}"),
                    ["image", p] => {
                        // open only a picture file: Explorer would run anything else
                        let pic = Path::new(p).extension().is_some_and(|x| ["bmp", "png", "jpg"].iter().any(|e| x.eq_ignore_ascii_case(e)));
                        if pic && Path::new(p).is_file() {
                            let _ = std::process::Command::new("explorer.exe").arg(p).spawn();
                        }
                        return format!("Snap saved: {p}{stock_note}");
                    }
                    _ => {}
                }
            }
            if t.elapsed() > Duration::from_secs(15) {
                let _ = std::fs::remove_file(&rq);
                return "No snap from deSpudder in 15 s (it snaps while an app streams the camera)".into();
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    const BUSY: &str = "settings.txt is busy (another program has it open): try again";

    pub struct App {
        dir: Option<PathBuf>,
        controls: Vec<Control>,
        /// settings.txt as last read or written ("" when there is none).
        text: String,
        /// The app's recent writes (newest last, at most `RECENT`) and when the newest was made.
        written: Vec<String>,
        written_at: SystemTime,
        applied: Option<(String, SystemTime)>,
        /// What is wrong with an outside edit, or with the app's last file operation.
        problem: Option<String>,
        changed: Arc<AtomicBool>,
        watch_failed: Arc<AtomicBool>,
        /// A slider being dragged: its key and value, and when the app last wrote.
        drag: Option<(&'static str, f64)>,
        last_write: Instant,
        entry: String,
        entry_msg: Option<Result<String, String>>,
        presets: Vec<(String, PathBuf)>,
        preset_name: String,
        preset_msg: Option<Result<String, String>>,
        raw_by_app: bool,
        camera: Option<Camera>,
        paused: bool,
        state: State,
        fps: f32,
        upload: Option<Arc<Vec<u8>>>,
        painted: bool,
        picture: bool,
        one_to_one: bool,
        pan: Vec2,
        hwnd: Option<HWND>,
        allow_capture: bool,
        /// SetWindowDisplayAffinity is in force as asked (false: say so in the toolbar).
        affinity_ok: bool,
        focused: bool,
        /// Refused reads of settings.txt in a row since the last good one.
        busy_tries: u32,
        /// The stock reference take, when it exists (looked for at start and on focus, not per frame).
        stock: Option<PathBuf>,
        /// Red text for this theme.
        err: Color32,
        snapping: Option<Arc<Mutex<Option<String>>>>,
        snap_msg: Option<String>,
    }

    impl App {
        pub fn new(cc: &eframe::CreationContext<'_>) -> App {
            let hwnd = cc.window_handle().ok().and_then(|h| match h.as_raw() {
                RawWindowHandle::Win32(w) => Some(HWND(w.hwnd.get() as *mut _)),
                _ => None,
            });
            // SPEC 9 (Liam): screenshots, screen sharing and Recall show the window blank unless allowed for this run;
            // eframe's wgpu window is still hidden here (shown after the first frame)
            let affinity_ok = hwnd.is_some_and(|h| unsafe { SetWindowDisplayAffinity(h, WDA_EXCLUDEFROMCAPTURE) }.is_ok());
            if let Some(rs) = &cc.wgpu_render_state {
                preview::init(rs);
            }
            style(&cc.egui_ctx);
            let dir = app_dir();
            let (changed, watch_failed) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
            if let Some(d) = &dir {
                watch::spawn(d.clone(), changed.clone(), watch_failed.clone(), cc.egui_ctx.clone());
            }
            App {
                dir,
                controls: controls(),
                text: String::new(),
                written: vec![],
                written_at: SystemTime::UNIX_EPOCH,
                applied: None,
                problem: None,
                changed,
                watch_failed,
                drag: None,
                last_write: Instant::now(),
                entry: String::new(),
                entry_msg: None,
                presets: vec![],
                preset_name: String::new(),
                preset_msg: None,
                raw_by_app: false,
                camera: None,
                paused: false,
                state: State::Starting,
                fps: 0.0,
                upload: None,
                painted: false,
                picture: false,
                one_to_one: false,
                pan: Vec2::ZERO,
                hwnd,
                allow_capture: false,
                affinity_ok,
                focused: true,
                busy_tries: 0,
                stock: stock_take(),
                err: rgb(DARK.error),
                snapping: None,
                snap_msg: None,
            }
        }

        fn file(&self, name: &str) -> Option<PathBuf> {
            self.dir.as_ref().map(|d| d.join(name))
        }

        /// Reads the files again after the folder changed; an outside edit reloads the controls and is checked.
        /// False when settings.txt could not be read just now (see `sync`).
        fn reload(&mut self) -> bool {
            self.applied = self.file("applied.txt").and_then(|p| read_stamped(&p));
            self.sync()
        }

        /// settings.txt read again: an outside edit reloads the controls and is checked; one that changes bypass
        /// makes Raw no longer the app's to drop on close.
        /// False when the read was refused.
        fn sync(&mut self) -> bool {
            // a read refused for a moment (a rename in flight, antivirus) is not an empty file: keep what we have, and
            // the caller neither edits the stale text nor forgets to read again
            let text = match self.file("settings.txt").map(std::fs::read_to_string) {
                Some(Ok(t)) => t,
                Some(Err(e)) if e.kind() != std::io::ErrorKind::NotFound => return false,
                _ => String::new(),
            };
            if text != self.text {
                if self.written.last() != Some(&text) {
                    let (s, warn) = Settings::parse(&text);
                    self.problem = warn.into_iter().chain(s.look_error().map(|e| format!("look keys: {e}"))).reduce(|a, b| a + "; " + &b);
                    self.written.clear();
                    if s.bypass != Settings::parse(&self.text).0.bypass {
                        self.raw_by_app = false;
                    }
                }
                self.text = text;
            }
            true
        }

        /// Writes settings.txt whole when the edit `f` (applied to the file as it is now, so an outside write that
        /// has not been noticed yet is kept) changes it; never only to create it. Snaps hold writes by disabling
        /// the controls.
        fn write(&mut self, f: impl FnOnce(&str) -> String) {
            self.last_write = Instant::now();
            if !self.sync() {
                // an edit of stale text would drop another writer's change
                crate::log_line("write skipped: settings.txt busy");
                self.problem = Some(BUSY.into());
                return;
            }
            let new = f(&self.text);
            if new != self.text {
                self.write_file(new);
            }
        }

        fn write_file(&mut self, new: String) {
            let Some(path) = self.file("settings.txt") else { return };
            let before = SystemTime::now();
            match std::fs::create_dir_all(self.dir.as_ref().unwrap()).and_then(|_| write_atomic(&path, &new)) {
                Ok(()) => {
                    // Raw is the app's to drop on close when one of its writes turned bypass on (Raw, More settings)
                    let (was, now) = (self.bypass(), Settings::parse(&new).0.bypass == Some(true));
                    if was != now {
                        self.raw_by_app = now;
                    }
                    // the file's own stamp: NTFS's coarse clock, as serve's applied.txt (a precise now() can be later)
                    let at = std::fs::metadata(&path).and_then(|m| m.modified()).unwrap_or(before);
                    self.written.push(new.clone());
                    let n = self.written.len().saturating_sub(RECENT);
                    self.written.drain(..n);
                    // which settings each write carried: a change serve never shows can be told from one never written
                    crate::log_line(&format!("wrote: {}", new.lines().filter(|l| !l.trim().is_empty()).collect::<Vec<_>>().join("; ")));
                    (self.text, self.written_at, self.problem) = (new, at, None);
                }
                Err(e) => {
                    crate::log_line(&format!("write failed: {e}"));
                    self.problem = Some(format!("{}: {e}", path.display()));
                }
            }
        }

        fn set(&mut self, key: &str, value: &str) {
            self.write(|t| edit(t, &[(key, value)], &[]));
        }

        fn bypass(&self) -> bool {
            Settings::parse(&self.text).0.bypass == Some(true)
        }

        fn toolbar(&mut self, ui: &mut egui::Ui) {
            let echo = (!self.written.is_empty())
                .then(|| echo(&self.written, self.written_at, self.applied.as_ref().map(|(t, m)| (t.as_str(), *m))));
            ui.horizontal(|ui| {
                ui.toggle_value(&mut self.paused, "Pause").on_hover_text("Stops the preview; the webcam and engine go off when no other app streams");
                let mut raw = self.bypass();
                if ui.add_enabled(self.snapping.is_none(), egui::Button::selectable(raw, "Raw")).on_hover_text("Every app sees the webcam unprocessed (bypass): use it to compare against deSpudder's picture").clicked() {
                    raw = !raw;
                    self.write(|t| if raw { edit(t, &[("bypass", "true")], &[]) } else { edit(t, &[], &["bypass"]) });
                }
                if ui.toggle_value(&mut self.one_to_one, "1:1").on_hover_text("Shows the picture pixel for pixel, unscaled; drag to pan").changed() {
                    self.pan = Vec2::ZERO;
                }
                // serve snaps only while an app streams the camera: Snap needs a live picture
                let live = self.camera.is_some() && self.state == State::Live && self.picture;
                let can = self.snapping.is_none() && self.dir.is_some() && live;
                let snap_b = ui.add_enabled(can, egui::Button::new("Snap"));
                let mut go = snap_b
                    .on_hover_text("Asks deSpudder to save one picture to your private snaps folder and opens it")
                    .on_disabled_hover_text("Snap needs a live picture")
                    .clicked()
                    .then_some(None);
                let stock_b = ui.add_enabled(can && self.stock.is_some(), egui::Button::new("Compare with stock"));
                let why = if self.stock.is_none() { "No stock reference yet: Device testing records it once" } else { "Snap needs a live picture" };
                if stock_b
                    .on_hover_text("Saves one picture: the webcam, your current settings and the stock camera (Realtek on, Windows defaults; recorded once, so the light may differ)")
                    .on_disabled_hover_text(why)
                    .clicked()
                {
                    go = Some(self.stock.clone());
                }
                if let Some(stock) = go {
                    let (out, dir, ctx) = (Arc::new(Mutex::new(None)), self.dir.clone().unwrap(), ui.ctx().clone());
                    self.snapping = Some(out.clone());
                    std::thread::spawn(move || {
                        let msg = snap(&dir, stock.as_deref());
                        *out.lock().unwrap_or_else(|p| p.into_inner()) = Some(msg);
                        ctx.request_repaint();
                    });
                }
                ui.menu_button("Menu", |ui| {
                    if ui.checkbox(&mut self.allow_capture, "Allow screen capture (this run only)").changed() {
                        let mode = if self.allow_capture { WDA_NONE } else { WDA_EXCLUDEFROMCAPTURE };
                        self.affinity_ok = self.hwnd.is_some_and(|h| unsafe { SetWindowDisplayAffinity(h, mode) }.is_ok());
                    }
                });
                if self.camera.is_some() && matches!(self.state, State::Live) {
                    ui.label(format!("{:.0} fps", self.fps));
                }
                if self.snapping.is_some() {
                    ui.label("Snapping");
                }
                match &echo {
                    // serve reads settings only while an app streams the camera
                    Some(Echo::Waiting) if self.camera.is_none() => ui.label("Applies when the camera is on"),
                    Some(Echo::Waiting) => ui.label("Waiting for deSpudder"),
                    Some(Echo::Applied(_)) => ui.label("Applied"),
                    _ => return,
                };
            });
            match echo {
                Some(Echo::Applied(ignored)) => ignored.into_iter().for_each(|l| {
                    ui.colored_label(self.err, l);
                }),
                Some(Echo::Other(t)) => {
                    ui.label(t);
                }
                _ => {}
            }
            if self.allow_capture && self.affinity_ok {
                ui.label("Screen capture is allowed for this run");
            }
            if !self.affinity_ok {
                let m = if self.allow_capture { "Could not allow screen capture" } else { "Screen capture is not blocked: this window can be captured" };
                ui.colored_label(self.err, m);
            }
            if self.watch_failed.load(Ordering::Acquire) {
                ui.colored_label(self.err, "Not watching the settings folder: outside edits show after a restart");
            }
            if let Some(m) = &self.problem {
                ui.colored_label(self.err, m);
            }
            if let Some(m) = &self.snap_msg {
                ui.label(m);
            }
        }

        fn picture(&mut self, ui: &mut egui::Ui, pal: &Palette) {
            let area = ui.available_rect_before_wrap();
            let resp = ui.allocate_rect(area, egui::Sense::drag());
            ui.painter().rect_filled(area, 8.0, rgb(pal.backdrop));
            let msg = match (&self.camera, self.state) {
                _ if self.paused => Some("Paused. The webcam and engine are off."),
                (None, _) => None,
                (Some(_), State::NotFound) => Some(NOT_FOUND),
                (Some(_), State::Starting) => Some("Starting the webcam. This takes about 15 s."),
                (Some(_), State::Busy) => Some("The webcam is in use by another app."),
                (Some(_), State::Locked) => Some("Another app is using the deSpudder camera. Retrying."),
                (Some(_), State::Stale) => Some("No picture for 5 s. Log: %ProgramData%\\deSpudder\\logs\\vcamsrc.log"),
                (Some(_), State::Unsupported) => Some("Unsupported format. Pause and resume to try again."),
                (Some(_), State::NoMf) => Some("Media Foundation did not start: no preview."),
                (Some(_), State::NoStart) => Some("No picture after 30 s; still waiting. Log: %ProgramData%\\deSpudder\\logs\\vcamsrc.log"),
                (Some(_), State::Live) if !self.picture => Some("Starting the webcam. This takes about 15 s."),
                (Some(_), State::Live) => None,
            };
            if let Some(m) = msg {
                let text = egui::WidgetText::from(m).into_galley(ui, Some(egui::TextWrapMode::Wrap), area.width() - 64.0, TextStyle::Body);
                ui.painter().galley(area.center() - text.size() / 2.0, text, ui.visuals().text_color());
                return;
            }
            if self.camera.is_none() {
                return;
            }
            let (w, h) = (crate::camera::W as f32, crate::camera::H as f32);
            let (rect, uv) = if self.one_to_one {
                // physical pixels: the picture unscaled, dragged to pan
                let ppp = ui.ctx().pixels_per_point();
                let shown = (area.size() * ppp).min(egui::vec2(w, h)).floor();
                self.pan = (self.pan - resp.drag_delta() * ppp).clamp(Vec2::ZERO, egui::vec2(w, h) - shown).round();
                // on whole physical pixels, so bilinear sampling does not blur them
                let min = ((area.center() - shown / ppp / 2.0) * ppp).round() / ppp;
                let rect = egui::Rect::from_min_size(min, shown / ppp);
                (rect, [self.pan.x / w, self.pan.y / h, (self.pan.x + shown.x) / w, (self.pan.y + shown.y) / h])
            } else {
                let s = (area.width() / w).min(area.height() / h);
                (egui::Rect::from_center_size(area.center(), egui::vec2(w, h) * s), [0.0, 0.0, 1.0, 1.0])
            };
            // kept until the next logic(), so a discarded pass does not lose the upload
            self.painted = true;
            let draw = preview::Draw { frame: self.upload.clone(), uv };
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, draw));
        }

        fn presets_ui(&mut self, ui: &mut egui::Ui) {
            ui.horizontal_wrapped(|ui| {
                for (name, path) in self.presets.clone() {
                    if ui.button(&name).on_hover_text(format!("Applies this preset (shows its name on the picture once)\n{}", path.display())).clicked() {
                        // as `vcamctl preset`: the preset's text with its name as the title card; Raw stays as it is
                        // (only the Raw toggle changes bypass)
                        self.sync();
                        let mut kv = vec![("label", name.as_str())];
                        if self.bypass() {
                            kv.push(("bypass", "true"));
                        }
                        match std::fs::read_to_string(&path) {
                            // written even when unchanged, so a repeat click shows the title card again
                            Ok(t) => self.write_file(set_keys(&t, &kv)),
                            Err(e) => self.problem = Some(format!("{}: {e}", path.display())),
                        }
                    }
                }
            });
            ui.horizontal(|ui| {
                let r = ui.add(egui::TextEdit::singleline(&mut self.preset_name).hint_text("Preset name").desired_width(180.0));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("Save preset").clicked() || enter {
                    self.preset_msg = Some(self.save_preset());
                }
            });
            match &self.preset_msg {
                Some(Ok(m)) => ui.label(m),
                Some(Err(m)) => ui.colored_label(self.err, m),
                None => return,
            };
        }

        fn save_preset(&mut self) -> Result<String, String> {
            let name = self.preset_name.trim().to_string();
            if !preset_name_ok(&name) {
                return Err("Use letters, digits, - and _ only (not a Windows device name such as con)".into());
            }
            let body = preset_text(&self.text);
            // a defaults preset is the way back after trying others: a comment, so the file is not empty
            let body = if body.trim().is_empty() { "# the defaults\n".to_string() } else { body };
            let dir = self.file("presets").ok_or("No APPDATA")?;
            let path = dir.join(format!("{name}.txt"));
            let existed = path.is_file();
            std::fs::create_dir_all(&dir).and_then(|_| write_atomic(&path, &body)).map_err(|e| format!("{}: {e}", path.display()))?;
            self.presets = presets();
            Ok(format!("{} {name}", if existed { "Replaced" } else { "Saved" }))
        }

        fn control_ui(&mut self, ui: &mut egui::Ui, c: &Control) {
            let set = value_of(&self.text, c.key);
            let label = ui.horizontal(|ui| {
                let l = ui.label(c.key).on_hover_text(c.help);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if set.is_some() {
                        let r = ui.button("Reset").on_hover_text(format!("Back to the default, {}", c.default));
                        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), format!("Reset {}", c.key)));
                        if r.clicked() {
                            self.write(|t| edit(t, &[], &[c.key]));
                        }
                    }
                });
                l.id
            });
            let label = label.inner;
            match c.kind {
                Kind::Slider(a, b) => {
                    let d: f64 = c.default.parse().unwrap_or(a);
                    let mut v = match self.drag {
                        Some((k, v)) if k == c.key => v,
                        _ => set.as_deref().and_then(|s| s.parse().ok()).unwrap_or(d),
                    };
                    ui.horizontal(|ui| {
                        ui.spacing_mut().slider_width = 220.0;
                        // the filled part of the rail in the accent (selection.bg_fill is the selected buttons' tint)
                        let r = ui.scope(|ui| {
                            ui.visuals_mut().selection.bg_fill = ui.visuals().hyperlink_color;
                            ui.add(egui::Slider::new(&mut v, a..=b).show_value(false)).labelled_by(label)
                        });
                        let r = r.inner;
                        // the default as a tick under the rail
                        let hr = r.rect.height() / 2.5;
                        let x = egui::lerp(r.rect.left() + hr..=r.rect.right() - hr, ((d - a) / (b - a)) as f32);
                        ui.painter().vline(x, r.rect.center().y + 5.0..=r.rect.bottom() + 2.0, Stroke::new(1.5, ui.visuals().weak_text_color()));
                        let t = ui.add(egui::DragValue::new(&mut v).range(a..=b).speed((b - a) / 200.0).max_decimals(3)).labelled_by(label);
                        let r = (r | t).on_hover_text(c.help);
                        if r.dragged() {
                            if r.changed() {
                                self.drag = Some((c.key, v));
                                if self.last_write.elapsed() >= Duration::from_millis(250) {
                                    self.set(c.key, &fmt(v));
                                }
                            }
                        } else if r.changed() {
                            self.set(c.key, &fmt(v));
                        }
                        if r.drag_stopped()
                            && let Some((k, v)) = self.drag.take()
                        {
                            self.set(k, &fmt(v));
                        }
                    });
                }
                Kind::Toggle => {
                    let mut on = set.as_deref().and_then(|s| s.parse().ok()).unwrap_or(c.default == "true");
                    let r = ui.checkbox(&mut on, "On").on_hover_text(c.help);
                    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), on, format!("{} On", c.key)));
                    if r.changed() {
                        self.set(c.key, &on.to_string());
                    }
                }
                Kind::Choice(options) => {
                    let cur = set.unwrap_or(c.default.clone());
                    ui.horizontal(|ui| {
                        for o in options {
                            let r = ui.selectable_label(cur == *o, *o).on_hover_text(c.help);
                            r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), cur == *o, format!("{} {o}", c.key)));
                            if r.clicked() && cur != *o {
                                self.set(c.key, o);
                            }
                        }
                    });
                }
            }
        }

        fn more_ui(&mut self, ui: &mut egui::Ui) {
            ui.horizontal(|ui| {
                let r = ui.add(egui::TextEdit::singleline(&mut self.entry).hint_text("key = value").desired_width(220.0));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("Apply").clicked() || enter {
                    self.sync();
                    let r = check_entry(&self.text, &self.entry);
                    if let Ok(t) = &r {
                        self.write(|_| t.clone());
                        self.entry.clear();
                    }
                    self.entry_msg = Some(r.map(|_| "Written".into()));
                }
            });
            match &self.entry_msg {
                Some(Ok(m)) => {
                    ui.label(m);
                }
                Some(Err(m)) => {
                    ui.colored_label(self.err, format!("Refused: {m}"));
                }
                None => {}
            }
            ui.label(RichText::new("cam_* keys stay on the camera until the next session.").weak());
            egui::CollapsingHeader::new("Settings file").default_open(false).show(ui, |ui| {
                let t = if self.text.is_empty() { "(empty: code defaults)" } else { self.text.as_str() };
                ui.label(RichText::new(t).monospace());
            });
        }
    }

    /// A card: heading, then its controls (not collapsible).
    fn card(ui: &mut egui::Ui, pal: &Palette, title: &str, add: impl FnOnce(&mut egui::Ui)) {
        egui::Frame::new().fill(rgb(pal.card)).corner_radius(8).inner_margin(16).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.heading(title);
            add(ui);
        });
        ui.add_space(8.0);
    }

    /// Segoe UI (regular and semibold) from C:\Windows\Fonts, egui's font as fallback; the fixed accent per theme.
    fn style(ctx: &egui::Context) {
        let mut fonts = egui::FontDefinitions::default();
        for (name, file) in [("segoe", "segoeui.ttf"), ("segoe-semibold", "seguisb.ttf")] {
            if let Ok(b) = std::fs::read(Path::new(r"C:\Windows\Fonts").join(file)) {
                fonts.font_data.insert(name.into(), Arc::new(egui::FontData::from_owned(b)));
            }
        }
        let fallback = fonts.families[&FontFamily::Proportional].clone();
        let has = |n: &str| fonts.font_data.contains_key(n);
        let regular: Vec<String> = has("segoe").then(|| "segoe".to_string()).into_iter().chain(fallback.clone()).collect();
        let semibold: Vec<String> = has("segoe-semibold").then(|| "segoe-semibold".to_string()).into_iter().chain(regular.clone()).collect();
        fonts.families.insert(FontFamily::Proportional, regular);
        fonts.families.insert(FontFamily::Name("semibold".into()), semibold);
        ctx.set_fonts(fonts);
        ctx.set_theme(egui::ThemePreference::System);
        for (theme, pal) in [(Theme::Dark, &DARK), (Theme::Light, &LIGHT)] {
            ctx.style_mut_of(theme, |s| {
                s.text_styles.insert(TextStyle::Heading, FontId::new(16.0, FontFamily::Name("semibold".into())));
                s.spacing.item_spacing = egui::vec2(8.0, 8.0);
                // no animations or cursor blink: both repaint on a timer
                s.animation_time = 0.0;
                s.visuals.text_cursor.blink = false;
                let v = &mut s.visuals;
                (v.panel_fill, v.window_fill) = (rgb(pal.bg), rgb(pal.card));
                v.selection.bg_fill = rgb(pal.selected);
                v.selection.stroke = Stroke::new(2.0, rgb(pal.accent));
                v.hyperlink_color = rgb(pal.accent);
                (v.window_shadow, v.popup_shadow) = (Default::default(), Default::default());
                v.window_stroke = Stroke::NONE;
                v.slider_trailing_fill = true;
                let w = &mut v.widgets;
                w.noninteractive.bg_stroke = Stroke::NONE;
                // focus shows the active look: an accent ring
                w.active.bg_stroke = Stroke::new(2.0, rgb(pal.accent));
                for x in [&mut w.noninteractive, &mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
                    x.corner_radius = CornerRadius::same(8);
                }
            });
        }
    }

    impl eframe::App for App {
        fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
            if self.changed.swap(false, Ordering::AcqRel) {
                if self.reload() {
                    self.busy_tries = 0;
                } else if self.busy_tries < 10 {
                    // a bounded retry (at most 10 x 250 ms), not a standing timer
                    self.busy_tries += 1;
                    self.changed.store(true, Ordering::Release);
                    ctx.request_repaint_after(Duration::from_millis(250));
                } else {
                    crate::log_line("reload: settings.txt still busy after 10 tries");
                    self.problem = Some(BUSY.into());
                    self.changed.store(true, Ordering::Release);
                }
            }
            // the presets folder is not watched: list it again when the window gets focus
            let focused = ctx.input(|i| i.viewport().focused) != Some(false);
            if focused && !self.focused {
                self.presets = presets();
                self.stock = stock_take();
            }
            self.focused = focused;
            if std::mem::take(&mut self.painted) {
                self.upload = None;
            }
            // the reader runs only while shown and not paused; dropping it shuts the source down
            let want = !self.paused && ctx.input(|i| i.viewport().minimized) != Some(true);
            if want != self.camera.is_some() {
                self.camera = want.then(|| Camera::start(ctx.clone()));
                (self.state, self.picture, self.upload) = (State::Starting, false, None);
            }
            if let Some(c) = &self.camera {
                let (state, frame, fps) = c.take();
                (self.state, self.fps) = (state, fps);
                if let Some(f) = frame {
                    (self.upload, self.picture) = (Some(Arc::new(f)), true);
                }
            }
            if let Some(m) = self.snapping.as_ref().and_then(|s| s.lock().unwrap_or_else(|p| p.into_inner()).take()) {
                (self.snap_msg, self.snapping) = (Some(m), None);
            }
        }

        fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
            let pal = if ui.ctx().theme() == Theme::Dark { &DARK } else { &LIGHT };
            self.err = rgb(pal.error);
            if self.bypass() {
                egui::Panel::top("raw").frame(egui::Frame::new().fill(rgb(RAW_BAR)).inner_margin(8)).show(ui, |ui| {
                    ui.label(RichText::new("Raw: every app sees the unprocessed webcam").color(Color32::WHITE).strong());
                });
            }
            let panel = egui::Frame::new().fill(rgb(pal.bg)).inner_margin(16);
            egui::Panel::right("settings").exact_size(340.0).resizable(false).frame(panel).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_enabled_ui(self.snapping.is_none(), |ui| {
                        card(ui, pal, "Presets", |ui| self.presets_ui(ui));
                        let controls = std::mem::take(&mut self.controls);
                        for g in GROUPS {
                            card(ui, pal, g, |ui| {
                                for c in controls.iter().filter(|c| c.group == g) {
                                    self.control_ui(ui, c);
                                }
                            });
                        }
                        self.controls = controls;
                        card(ui, pal, "More settings", |ui| self.more_ui(ui));
                    });
                });
            });
            egui::CentralPanel::default().frame(panel).show(ui, |ui| {
                egui::Panel::bottom("toolbar").frame(egui::Frame::new().inner_margin(egui::Margin { top: 8, ..Default::default() })).show(ui, |ui| self.toolbar(ui));
                self.picture(ui, pal);
            });
        }

        fn on_exit(&mut self) {
            crate::log_line("exit: window closed");
            self.camera = None;
            // a pending snap nobody will wait for: serve must not take it in a later call
            if self.snapping.is_some()
                && let Some(p) = self.file("snap-request.txt")
            {
                let _ = std::fs::remove_file(p);
            }
            // the Raw switch goes off on close only if this run turned it on (sync clears that after an outside edit)
            self.sync();
            if self.raw_by_app && self.bypass() {
                self.write(|t| edit(t, &[], &["bypass"]));
            }
        }
    }
}
