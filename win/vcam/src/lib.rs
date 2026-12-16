//! vcamsrc.dll: the deSpudder virtual camera's media source (Round 2 Stage 0 item 3, plans/R2-PLAN.md), a Rust port of
//! the structure of smourier/VCamSample's VCamSampleSource (MIT). Windows' camera services (Frame Server, LocalService
//! in session 0, and Frame Server Monitor) load it; frames come from the engine (vcamctl) through the shared objects in
//! proto.rs. It logs only events, names and counts (never pixels) to %ProgramData%\deSpudder\logs\vcamsrc.log.

pub mod proto;

#[cfg(windows)]
pub mod sec;
#[cfg(windows)]
mod source;

/// Append one line to %ProgramData%\deSpudder\logs\vcamsrc.log (the install script creates the folder and lets
/// LocalService write it). Failures are ignored: logging must never break the camera.
#[cfg(windows)]
pub fn log(msg: &str) {
    use std::io::Write;
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock();
    let dir = std::path::PathBuf::from(std::env::var_os("ProgramData").unwrap_or_else(|| "C:\\ProgramData".into())).join("deSpudder\\logs");
    let exe = std::env::current_exe().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).unwrap_or_default();
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("vcamsrc.log")) {
        let _ = writeln!(f, "{t:.3} pid {} {exe}: {msg}", std::process::id());
    }
}

/// IDXGIKeyedMutex::AcquireSync; Ok(false) on a timeout (WAIT_TIMEOUT), which the generated wrapper reports as success (WAIT_TIMEOUT
/// is a success code), so it must be read from the raw HRESULT.
#[cfg(windows)]
pub fn keyed_acquire(km: &windows::Win32::Graphics::Dxgi::IDXGIKeyedMutex, key: u64, ms: u32) -> windows::core::Result<bool> {
    use windows::core::Interface;
    let hr = unsafe { (Interface::vtable(km).AcquireSync)(km.as_raw(), key, ms) };
    hr.ok()?;
    // WAIT_ABANDONED (0x80): the last holder died; the mutex is ours all the same.
    Ok(hr.0 == 0 || hr.0 == 0x80)
}

#[cfg(windows)]
mod dll {
    use crate::proto::CLSID_VCAM;
    use core::ffi::c_void;
    use windows::Win32::Foundation::*;
    use windows::Win32::System::Com::IClassFactory;
    use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
    use windows::Win32::System::Registry::*;
    use windows::core::{BOOL, GUID, HRESULT, Interface, PCWSTR, w};

    static mut MODULE: HMODULE = HMODULE(core::ptr::null_mut());

    #[unsafe(no_mangle)]
    extern "system" fn DllMain(module: HMODULE, reason: u32, _: *mut c_void) -> BOOL {
        if reason == 1 {
            // DLL_PROCESS_ATTACH
            unsafe { MODULE = module };
        }
        TRUE
    }

    #[unsafe(no_mangle)]
    extern "system" fn DllGetClassObject(clsid: *const GUID, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        unsafe {
            if out.is_null() {
                return E_POINTER;
            }
            *out = core::ptr::null_mut();
            if *clsid != GUID::from_u128(CLSID_VCAM) {
                return CLASS_E_CLASSNOTAVAILABLE;
            }
            let f: IClassFactory = crate::source::ClassFactory.into();
            f.query(iid, out)
        }
    }

    /// Always S_FALSE: the camera services keep objects alive across calls; unloading under them is never worth it.
    #[unsafe(no_mangle)]
    extern "system" fn DllCanUnloadNow() -> HRESULT {
        S_FALSE
    }

    fn clsid_key() -> Vec<u16> {
        format!("Software\\Classes\\CLSID\\{{{:?}}}", GUID::from_u128(CLSID_VCAM)).encode_utf16().chain([0]).collect()
    }

    /// regsvr32 (admin): HKLM, since the camera services must find the class (a virtual camera cannot use HKCU).
    #[unsafe(no_mangle)]
    extern "system" fn DllRegisterServer() -> HRESULT {
        unsafe {
            let mut path = [0u16; 1024];
            let n = GetModuleFileNameW(Some(MODULE), &mut path) as usize;
            if n == 0 || n >= path.len() {
                return E_FAIL;
            }
            let mut key = [clsid_key(), Vec::new()].concat();
            key.pop();
            key.extend("\\InprocServer32".encode_utf16().chain([0]));
            let mut h = HKEY::default();
            if let Err(e) = RegCreateKeyExW(HKEY_LOCAL_MACHINE, PCWSTR(key.as_ptr()), None, None, REG_OPTION_NON_VOLATILE, KEY_WRITE, None, &mut h, None).ok() {
                return e.code();
            }
            let bytes = |s: &[u16]| core::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2).to_vec();
            let file: Vec<u16> = path[..n].iter().copied().chain([0]).collect();
            let both: Vec<u16> = "Both".encode_utf16().chain([0]).collect();
            let r1 = RegSetValueExW(h, None, None, REG_SZ, Some(&bytes(&file)));
            let r2 = RegSetValueExW(h, w!("ThreadingModel"), None, REG_SZ, Some(&bytes(&both)));
            let _ = RegCloseKey(h);
            if r1.is_err() { r1.to_hresult() } else { r2.to_hresult() }
        }
    }

    #[unsafe(no_mangle)]
    extern "system" fn DllUnregisterServer() -> HRESULT {
        unsafe {
            let key = clsid_key();
            match RegDeleteTreeW(HKEY_LOCAL_MACHINE, PCWSTR(key.as_ptr())) {
                e if e == ERROR_FILE_NOT_FOUND => S_OK,
                e => e.to_hresult(),
            }
        }
    }
}
