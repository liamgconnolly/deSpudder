//! What the engine (vcamctl) and the media source (vcamsrc.dll, inside the Windows camera service) agree on.
//! plans/R2-PLAN.md "Design fixed for this round": the engine makes the Start/Stop events; the camera-service side makes
//! the shared section, the per-frame event and the shared NV12 textures (it holds SeCreateGlobalPrivilege); a ring of 3,
//! newest frame wins; the header's read counter is the liveness signal; the sample time is the engine's, passed through.

use core::sync::atomic::{AtomicI64, AtomicU32, AtomicU64};

/// The media source's COM class (HKLM\Software\Classes\CLSID\{...}\InprocServer32).
pub const CLSID_VCAM: u128 = 0xe6d62a67_c1f2_451b_abd4_6bdc757e7863;
/// Attribute GUIDs the engine sets on the virtual camera (IMFVirtualCamera is an IMFAttributes). Not device properties:
/// IMFVirtualCamera::AddProperty needs an administrator caller (Microsoft docs), so a user-run engine gets Access denied.
pub const ATTR_BASE: u128 = 0xae102cd3_1d8d_47c9_8ae3_916befa0307f;
pub const ATTR_SUFFIX: u128 = ATTR_BASE; // string: random name suffix for every shared object
pub const ATTR_SID: u128 = ATTR_BASE + 1; // string: the engine user's SID (S-1-5-...)
pub const ATTR_SESSION: u128 = ATTR_BASE + 2; // u32: the engine's session id
pub const ATTR_FORCE_CPU: u128 = ATTR_BASE + 3; // u32: 1 = ignore the D3D manager, deliver system-memory samples
pub const ATTR_D3D_AWARE: u128 = ATTR_BASE + 4; // u32: 1 = the source reports MF_SA_D3D11_AWARE (experiment: does it bring SetD3DManager?)
pub const ATTR_OWN_ALLOC: u128 = ATTR_BASE + 5; // u32: the source allocates its own GPU samples on its device (experiment): 1 legacy shared, 2 legacy shared + keyed mutex, 3 NT handle + keyed mutex
pub const FRIENDLY_NAME: &str = "deSpudder probe";
/// The own-allocator mode `vcamctl run` uses unless told otherwise (3: NT handle + keyed mutex; NT handles are what
/// Frame Server can share with apps, and the keyed mutex orders our GPU write before the app's read); also what a source
/// made before any config arrived assumes.
pub const DEFAULT_OWN_MODE: u32 = 3;

/// The engine's config for the installed (System-lifetime) camera, which no attributes reach: written by `vcamctl run`
/// to %ProgramData%\deSpudder\vcam\engine.cfg (the install script lets only the installing user write that folder, and
/// LocalService read it), read by the source each time an app opens the camera.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineCfg {
    pub suffix: String,
    pub sid: String,
    pub session: u32,
    pub force_cpu: bool,
    pub d3d_aware: bool,
    pub own_mode: u32,
}

pub fn cfg_path() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os("ProgramData").unwrap_or_else(|| "C:\\ProgramData".into())).join("deSpudder\\vcam\\engine.cfg")
}

impl EngineCfg {
    pub fn to_text(&self) -> String {
        format!(
            "suffix={}\nsid={}\nsession={}\nforce_cpu={}\nd3d_aware={}\nown_mode={}\n",
            self.suffix, self.sid, self.session, self.force_cpu as u32, self.d3d_aware as u32, self.own_mode
        )
    }
    /// None unless every key is there and parses (validation of the values is the reader's).
    pub fn parse(text: &str) -> Option<EngineCfg> {
        let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('=')).map(str::trim);
        let num = |k: &str| get(k)?.parse::<u32>().ok();
        Some(EngineCfg {
            suffix: get("suffix")?.to_string(),
            sid: get("sid")?.to_string(),
            session: num("session")?,
            force_cpu: num("force_cpu")? != 0,
            d3d_aware: num("d3d_aware")? != 0,
            own_mode: num("own_mode")?,
        })
    }
}

pub const MAGIC: u32 = u32::from_le_bytes(*b"DSPD");
pub const VERSION: u32 = 2;
pub const W: u32 = 1920;
pub const H: u32 = 1080;
pub const RING: usize = 3;
/// 30 fps in 100 ns units (the media type's frame rate; samples carry the engine's own time).
pub const FRAME_100NS: i64 = 333_333;

/// Global\ names for one engine run; the suffix is random per run.
pub fn name(suffix: &str, what: &str) -> String {
    format!("Global\\deSpudder-{suffix}-{what}")
}
pub fn tex_name(suffix: &str, i: usize) -> String {
    name(suffix, &format!("tex{i}"))
}

/// The shared section (created by the camera-service side, mapped read-write by both).
#[repr(C)]
pub struct Header {
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub width: AtomicU32,
    pub height: AtomicU32,
    pub service_pid: AtomicU32,
    pub engine_pid: AtomicU32,
    /// Frames written by the engine; the newest is in slot (write_seq - 1) % RING. 0: none yet.
    pub write_seq: AtomicU64,
    /// Per slot: the write_seq value of the frame in it, and the sample time (100 ns) the engine stamped on it.
    pub slot_seq: [AtomicU64; RING],
    pub slot_time: [AtomicI64; RING],
    /// Samples the media source delivered (the engine's liveness signal), and the last one's sample time.
    pub read_count: AtomicU64,
    pub last_read_time: AtomicI64,
    /// Samples delivered as GPU (DXGI) buffers and as system-memory buffers.
    pub gpu_samples: AtomicU64,
    pub cpu_samples: AtomicU64,
    /// Frames the source never sent: a newer one was ready when the app asked (newest wins), or its delivery failed.
    pub newer_skips: AtomicU64,
    pub deliver_fails: AtomicU64,
}

pub const SECTION_BYTES: usize = 4096;
const _: () = assert!(core::mem::size_of::<Header>() <= SECTION_BYTES);

/// The dummy frame carries its own sample time in the Y plane: 64 blocks of 16x16 along the top edge, 235 for a 1 bit
/// and 16 for a 0, least significant bit first. A consumer that reads the frame can check the time arrived unchanged.
pub const STAMP_BLOCK: usize = 16;
pub fn stamp(y: &mut [u8], pitch: usize, value: i64) {
    for bit in 0..64 {
        let v = if (value as u64 >> bit) & 1 == 1 { 235 } else { 16 };
        for row in 0..STAMP_BLOCK {
            let s = row * pitch + bit * STAMP_BLOCK;
            y[s..s + STAMP_BLOCK].fill(v);
        }
    }
}
pub fn read_stamp(y: &[u8], pitch: usize) -> i64 {
    (0..64).fold(0u64, |acc, bit| {
        let c = y[(STAMP_BLOCK / 2) * pitch + bit * STAMP_BLOCK + STAMP_BLOCK / 2];
        acc | (((c > 128) as u64) << bit)
    }) as i64
}

#[cfg(test)]
mod tests {
    #[test]
    fn cfg_round_trip() {
        let c = super::EngineCfg { suffix: "0123456789abcdef".into(), sid: "S-1-5-21-1-2-3-1001".into(), session: 2, force_cpu: false, d3d_aware: true, own_mode: 3 };
        assert_eq!(super::EngineCfg::parse(&c.to_text()), Some(c.clone()));
        assert_eq!(super::EngineCfg::parse(&c.to_text().replace("own_mode=3\n", "")), None);
        assert_eq!(super::EngineCfg::parse(&c.to_text().replace("session=2", "session=x")), None);
    }

    #[test]
    fn stamp_round_trip() {
        let pitch = 2048;
        let mut y = vec![80u8; pitch * 32];
        for v in [0i64, 1, -1, 133_456_789_012_345, i64::MIN, i64::MAX] {
            super::stamp(&mut y, pitch, v);
            assert_eq!(super::read_stamp(&y, pitch), v);
        }
    }
}
