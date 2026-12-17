//! Outside edits: a thread waits on `%APPDATA%\deSpudder`'s change notification (no polling), raises `changed` and
//! wakes the UI.

use eframe::egui;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Foundation::WAIT_OBJECT_0;
use windows::Win32::Storage::FileSystem::*;
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
use windows::core::HSTRING;

pub fn spawn(dir: PathBuf, changed: Arc<AtomicBool>, ctx: egui::Context) {
    std::thread::spawn(move || {
        loop {
            // a fresh install has no folder yet: watch its parent until it appears
            let here = dir.is_dir();
            let Some(path) = (if here { Some(dir.as_path()) } else { dir.parent() }) else { return };
            let filter = FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_DIR_NAME;
            let Ok(h) = (unsafe { FindFirstChangeNotificationW(&HSTRING::from(path.as_os_str()), false, filter) }) else { return };
            while unsafe { WaitForSingleObject(h, INFINITE) } == WAIT_OBJECT_0 {
                changed.store(true, Ordering::Release);
                ctx.request_repaint();
                if here != dir.is_dir() || unsafe { FindNextChangeNotification(h) }.is_err() {
                    break;
                }
            }
            let _ = unsafe { FindCloseChangeNotification(h) };
            // the folder came or went; a brief pause keeps a failing watch from spinning
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}
