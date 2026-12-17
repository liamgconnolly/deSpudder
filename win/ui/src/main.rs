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
    let mut opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("deSpudder")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([960.0, 600.0]),
        ..Default::default()
    };
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut opts.wgpu_options.wgpu_setup {
        c.power_preference = eframe::wgpu::PowerPreference::LowPower;
    }
    eframe::run_native("deSpudder", opts, Box::new(|cc| Ok(Box::new(app::App::new(cc)))))
}

#[cfg(windows)]
mod app {
    use crate::camera::{Camera, State};
    use crate::{preview, watch};
    use clearvideo::settings::Settings;
    use clearvideo::snap::{set_keys, snap_request, write_atomic};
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
    const RED: Color32 = Color32::from_rgb(0xc4, 0x2b, 0x1c);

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

    /// The presets: `%APPDATA%\deSpudder\presets`, then the repo's `win\presets` above the exe (vcamctl's order).
    fn presets() -> Vec<(String, PathBuf)> {
        let mut dirs: Vec<PathBuf> = app_dir().map(|d| d.join("presets")).into_iter().collect();
        let exe = std::env::current_exe().ok();
        dirs.extend(exe.iter().flat_map(|e| e.ancestors()).map(|a| a.join("win").join("presets")).find(|d| d.is_dir()));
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

    /// A snap of the live settings (vcamctl's `snap`): the stale result removed, the request written, the result
    /// taken once it has an `image` or `error` line, the image opened in Explorer; the request removed after 15 s.
    fn snap(dir: &Path) -> String {
        let Some(home) = std::env::var_os("USERPROFILE") else { return "No USERPROFILE".into() };
        let out = ["Projects", "deSpudder", "recordings", "private", "snaps"].iter().fold(PathBuf::from(home), |p, c| p.join(c));
        let (rq, rs) = (dir.join("snap-request.txt"), dir.join("snap-result.txt"));
        let _ = std::fs::remove_file(&rs);
        if let Err(e) = write_atomic(&rq, &snap_request(&out.display().to_string(), &[("live", "live")])) {
            return format!("Snap: {}: {e}", rq.display());
        }
        let t = Instant::now();
        loop {
            for l in std::fs::read_to_string(&rs).unwrap_or_default().lines() {
                match l.splitn(2, '\t').collect::<Vec<_>>()[..] {
                    ["error", e] => return format!("Snap failed in deSpudder: {e}"),
                    ["image", p] => {
                        let _ = std::process::Command::new("explorer.exe").arg(p).spawn();
                        return format!("Snap saved: {p}");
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

    pub struct App {
        dir: Option<PathBuf>,
        controls: Vec<Control>,
        /// settings.txt as last read or written ("" when there is none).
        text: String,
        /// The app's last write and when it was made.
        written: Option<(String, SystemTime)>,
        applied: Option<(String, SystemTime)>,
        /// What is wrong with an outside edit, or with the app's last file operation.
        problem: Option<String>,
        changed: Arc<AtomicBool>,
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
        picture: bool,
        one_to_one: bool,
        pan: Vec2,
        hwnd: Option<HWND>,
        allow_capture: bool,
        snapping: Option<Arc<Mutex<Option<String>>>>,
        snap_msg: Option<String>,
    }

    impl App {
        pub fn new(cc: &eframe::CreationContext<'_>) -> App {
            let hwnd = cc.window_handle().ok().and_then(|h| match h.as_raw() {
                RawWindowHandle::Win32(w) => Some(HWND(w.hwnd.get() as *mut _)),
                _ => None,
            });
            // SPEC 9 (Liam): screenshots, screen sharing and Recall show the window blank unless allowed for this run
            if let Some(h) = hwnd {
                let _ = unsafe { SetWindowDisplayAffinity(h, WDA_EXCLUDEFROMCAPTURE) };
            }
            if let Some(rs) = &cc.wgpu_render_state {
                preview::init(rs);
            }
            style(&cc.egui_ctx);
            let dir = app_dir();
            let changed = Arc::new(AtomicBool::new(true));
            if let Some(d) = &dir {
                watch::spawn(d.clone(), changed.clone(), cc.egui_ctx.clone());
            }
            App {
                dir,
                controls: controls(),
                text: String::new(),
                written: None,
                applied: None,
                problem: None,
                changed,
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
                state: State::NotFound,
                fps: 0.0,
                upload: None,
                picture: false,
                one_to_one: false,
                pan: Vec2::ZERO,
                hwnd,
                allow_capture: false,
                snapping: None,
                snap_msg: None,
            }
        }

        fn file(&self, name: &str) -> Option<PathBuf> {
            self.dir.as_ref().map(|d| d.join(name))
        }

        /// Reads the files again after the folder changed; an outside edit reloads the controls and is checked.
        fn reload(&mut self) {
            let text = self.file("settings.txt").and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
            if text != self.text {
                if self.written.as_ref().is_none_or(|(w, _)| *w != text) {
                    let (s, warn) = Settings::parse(&text);
                    self.problem = warn.into_iter().chain(s.look_error().map(|e| format!("look keys: {e}"))).reduce(|a, b| a + "; " + &b);
                    self.written = None;
                }
                self.text = text;
            }
            self.applied = self.file("applied.txt").and_then(|p| read_stamped(&p));
            self.presets = presets();
        }

        /// Writes settings.txt whole (never only to create it); snaps hold writes by disabling the controls.
        fn write(&mut self, new: String) {
            self.last_write = Instant::now();
            let Some(path) = self.file("settings.txt") else { return };
            if new == self.text {
                return;
            }
            let at = SystemTime::now();
            let r = std::fs::create_dir_all(self.dir.as_ref().unwrap()).and_then(|_| write_atomic(&path, &new));
            match r {
                Ok(()) => {
                    (self.text, self.written, self.problem) = (new.clone(), Some((new, at)), None);
                }
                Err(e) => self.problem = Some(format!("{}: {e}", path.display())),
            }
        }

        fn set(&mut self, key: &str, value: &str) {
            self.write(edit(&self.text, &[(key, value)], &[]));
        }

        fn bypass(&self) -> bool {
            Settings::parse(&self.text).0.bypass == Some(true)
        }

        fn toolbar(&mut self, ui: &mut egui::Ui) {
            let echo = self.written.as_ref().map(|(w, at)| echo(w, *at, self.applied.as_ref().map(|(t, m)| (t.as_str(), *m))));
            ui.horizontal(|ui| {
                ui.toggle_value(&mut self.paused, "Pause").on_hover_text("Stops the preview; the webcam and engine go off when no other app streams");
                let mut raw = self.bypass();
                if ui.add_enabled(self.snapping.is_none(), egui::Button::selectable(raw, "Raw")).clicked() {
                    raw = !raw;
                    self.raw_by_app = raw;
                    let new = if raw { edit(&self.text, &[("bypass", "true")], &[]) } else { edit(&self.text, &[], &["bypass"]) };
                    self.write(new);
                }
                if ui.toggle_value(&mut self.one_to_one, "1:1").changed() {
                    self.pan = Vec2::ZERO;
                }
                if ui.add_enabled(self.snapping.is_none() && self.dir.is_some(), egui::Button::new("Snap")).clicked() {
                    let (out, dir, ctx) = (Arc::new(Mutex::new(None)), self.dir.clone().unwrap(), ui.ctx().clone());
                    self.snapping = Some(out.clone());
                    std::thread::spawn(move || {
                        let msg = snap(&dir);
                        *out.lock().unwrap_or_else(|p| p.into_inner()) = Some(msg);
                        ctx.request_repaint();
                    });
                }
                ui.menu_button("Menu", |ui| {
                    if ui.checkbox(&mut self.allow_capture, "Allow screen capture (this run only)").changed()
                        && let Some(h) = self.hwnd
                    {
                        let _ = unsafe { SetWindowDisplayAffinity(h, if self.allow_capture { WDA_NONE } else { WDA_EXCLUDEFROMCAPTURE }) };
                    }
                });
                if self.camera.is_some() && matches!(self.state, State::Live) {
                    ui.label(format!("{:.0} fps", self.fps));
                }
                if self.snapping.is_some() {
                    ui.label("Snapping");
                }
                match &echo {
                    Some(Echo::Waiting) => ui.label("Waiting for deSpudder"),
                    Some(Echo::Applied(_)) => ui.label("Applied"),
                    _ => return,
                };
            });
            match echo {
                Some(Echo::Applied(ignored)) => ignored.into_iter().for_each(|l| {
                    ui.colored_label(RED, l);
                }),
                Some(Echo::Other(t)) => {
                    ui.label(t);
                }
                _ => {}
            }
            if let Some(m) = &self.problem {
                ui.colored_label(RED, m);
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
                (Some(_), State::Unsupported) => Some("Unsupported format"),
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
                let rect = egui::Rect::from_center_size(area.center(), shown / ppp);
                (rect, [self.pan.x / w, self.pan.y / h, (self.pan.x + shown.x) / w, (self.pan.y + shown.y) / h])
            } else {
                let s = (area.width() / w).min(area.height() / h);
                (egui::Rect::from_center_size(area.center(), egui::vec2(w, h) * s), [0.0, 0.0, 1.0, 1.0])
            };
            let draw = preview::Draw { frame: self.upload.take(), uv };
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, draw));
        }

        fn presets_ui(&mut self, ui: &mut egui::Ui) {
            ui.horizontal_wrapped(|ui| {
                for (name, path) in self.presets.clone() {
                    if ui.button(&name).on_hover_text(path.display().to_string()).clicked() {
                        // as `vcamctl preset`: the preset's text with its name as the title card
                        match std::fs::read_to_string(&path) {
                            Ok(t) => self.write(set_keys(&t, &[("label", &name)])),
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
                Some(Err(m)) => ui.colored_label(RED, m),
                None => return,
            };
        }

        fn save_preset(&mut self) -> Result<String, String> {
            let name = self.preset_name.trim().to_string();
            if !preset_name_ok(&name) {
                return Err("Use letters, digits, - and _ only".into());
            }
            let dir = self.file("presets").ok_or("No APPDATA")?;
            let path = dir.join(format!("{name}.txt"));
            std::fs::create_dir_all(&dir).and_then(|_| write_atomic(&path, &preset_text(&self.text))).map_err(|e| format!("{}: {e}", path.display()))?;
            self.presets = presets();
            Ok(format!("Saved {name}"))
        }

        fn control_ui(&mut self, ui: &mut egui::Ui, c: &Control) {
            let set = value_of(&self.text, c.key);
            let label = ui.horizontal(|ui| {
                let l = ui.label(c.key);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if set.is_some() && ui.button("Reset").on_hover_text(format!("Back to the default, {}", c.default)).clicked() {
                        self.write(edit(&self.text, &[], &[c.key]));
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
                        let r = ui.add(egui::Slider::new(&mut v, a..=b).show_value(false)).labelled_by(label);
                        // the default as a tick under the rail
                        let hr = r.rect.height() / 2.5;
                        let x = egui::lerp(r.rect.left() + hr..=r.rect.right() - hr, ((d - a) / (b - a)) as f32);
                        ui.painter().vline(x, r.rect.center().y + 5.0..=r.rect.bottom() + 2.0, Stroke::new(1.5, ui.visuals().weak_text_color()));
                        let t = ui.add(egui::DragValue::new(&mut v).range(a..=b).speed((b - a) / 200.0).max_decimals(3)).labelled_by(label);
                        let r = r | t;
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
                    if ui.checkbox(&mut on, "On").labelled_by(label).changed() {
                        self.set(c.key, &on.to_string());
                    }
                }
                Kind::Choice(options) => {
                    let cur = set.unwrap_or(c.default.clone());
                    ui.horizontal(|ui| {
                        for o in options {
                            if ui.selectable_label(cur == *o, *o).labelled_by(label).clicked() && cur != *o {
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
                    let r = check_entry(&self.text, &self.entry);
                    if let Ok(t) = &r {
                        self.write(t.clone());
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
                    ui.colored_label(RED, format!("Refused: {m}"));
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
                self.reload();
            }
            // the reader runs only while shown and not paused; dropping it shuts the source down
            let want = !self.paused && ctx.input(|i| i.viewport().minimized) != Some(true);
            if want != self.camera.is_some() {
                self.camera = want.then(|| Camera::start(ctx.clone()));
                (self.state, self.picture, self.upload) = (State::NotFound, false, None);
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
            if self.bypass() {
                egui::Panel::top("raw").frame(egui::Frame::new().fill(RED).inner_margin(8)).show(ui, |ui| {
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
            self.camera = None;
            // the Raw switch goes off on close only if this run turned it on
            if self.raw_by_app {
                self.reload();
                if self.bypass() {
                    self.write(edit(&self.text, &[], &["bypass"]));
                }
            }
        }
    }
}
