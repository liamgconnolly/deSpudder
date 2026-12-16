//! Security descriptors for the shared objects: only SYSTEM, LocalService and the engine's user (plans/R2-PLAN.md).

use windows::Win32::Foundation::*;
use windows::Win32::Security::Authorization::*;
use windows::Win32::Security::*;
use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
use windows::core::{PCWSTR, PWSTR};

/// A SECURITY_ATTRIBUTES built from SDDL; the descriptor is freed on drop.
pub struct Sa {
    pub sa: SECURITY_ATTRIBUTES,
    psd: PSECURITY_DESCRIPTOR,
}

impl Sa {
    /// Full access for SYSTEM, LocalService and `user_sid`; nobody else. With `label`, a medium mandatory label (no
    /// write-up), so the engine at medium integrity may open what the camera service (system integrity) creates.
    pub fn for_user(user_sid: &str, label: bool) -> windows::core::Result<Sa> {
        let sddl = format!("D:P(A;;GA;;;SY)(A;;GA;;;LS)(A;;GA;;;{user_sid}){}", if label { "S:(ML;;NW;;;ME)" } else { "" });
        let w: Vec<u16> = sddl.encode_utf16().chain([0]).collect();
        let mut psd = PSECURITY_DESCRIPTOR::default();
        unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(PCWSTR(w.as_ptr()), SDDL_REVISION_1, &mut psd, None)? };
        Ok(Sa { sa: SECURITY_ATTRIBUTES { nLength: size_of::<SECURITY_ATTRIBUTES>() as u32, lpSecurityDescriptor: psd.0, bInheritHandle: FALSE }, psd })
    }
}

impl Drop for Sa {
    fn drop(&mut self) {
        unsafe {
            let _ = LocalFree(Some(HLOCAL(self.psd.0)));
        }
    }
}

/// The current process user's SID as a string (S-1-5-21-...).
pub fn current_user_sid() -> windows::core::Result<String> {
    unsafe {
        let mut tok = HANDLE::default();
        OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut tok)?;
        let mut len = 0u32;
        let _ = GetTokenInformation(tok, TokenUser, None, 0, &mut len);
        let mut buf = vec![0u8; len as usize];
        let r = GetTokenInformation(tok, TokenUser, Some(buf.as_mut_ptr() as *mut _), len, &mut len);
        let _ = CloseHandle(tok);
        r?;
        let user = &*(buf.as_ptr() as *const TOKEN_USER);
        let mut s = PWSTR::null();
        ConvertSidToStringSidW(user.User.Sid, &mut s)?;
        let out = s.to_string().unwrap_or_default();
        let _ = LocalFree(Some(HLOCAL(s.0 as *mut _)));
        Ok(out)
    }
}

/// Rejects anything that is not a plain SID string, so it can be pasted into SDDL safely.
pub fn is_sid(s: &str) -> bool {
    // A domain or local account (S-1-5-21-...) only: never a well-known group such as Everyone.
    s.starts_with("S-1-5-21-") && s.len() < 200 && s[4..].split('-').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

/// Rejects a name suffix with anything but [0-9a-f] (it becomes part of Global\ object names).
pub fn is_suffix(s: &str) -> bool {
    (8..=32).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
}
