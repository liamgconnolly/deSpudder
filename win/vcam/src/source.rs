//! The media source: Activator (IMFActivate, what the camera services create), MediaSource and MediaStream, following
//! VCamSampleSource's structure. One stream, NV12 1920x1080 30 fps. Frames are not generated here: on stream start the
//! source creates the shared section, frame event and three shared NV12 textures (proto.rs), signals the engine's Start
//! event, and from then on answers each RequestSample with the newest engine frame: a GPU copy into the allocator's
//! texture when the sample is a DXGI buffer (on the manager's device, or the texture's own device if it is
//! multithread-protected), else a CPU copy, stamped with the engine's own sample time.

use crate::log;
use crate::proto::*;
use crate::sec::{Sa, is_sid, is_suffix};
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Media::KernelStreaming::*;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::Win32::System::Com::*;
use windows::Win32::System::Memory::*;
use windows::Win32::System::Threading::*;
use windows::Win32::Security::IsTokenRestricted;
use windows::core::*;

/// Log a COM method's failure (Frame Server reports little): `what` names the call.
fn logged<T>(what: &str, r: Result<T>) -> Result<T> {
    if let Err(er) = &r {
        log(&format!("{what} failed: {er}"));
    }
    r
}

/// A device's adapter LUID as (high, low), for the log: both ends of a copy must share an adapter.
fn luid(d: &ID3D11Device) -> Option<(i32, u32)> {
    unsafe { d.cast::<IDXGIDevice>().and_then(|g| g.GetAdapter()).and_then(|a| a.GetDesc()).map(|d| (d.AdapterLuid.HighPart, d.AdapterLuid.LowPart)).ok() }
}

fn e<T>(hr: HRESULT, why: &str) -> Result<T> {
    log(&format!("error {:#010x}: {why}", hr.0));
    Err(Error::new(hr, why))
}

// ---------------------------------------------------------------- class factory

#[implement(IClassFactory)]
pub struct ClassFactory;

impl IClassFactory_Impl for ClassFactory_Impl {
    fn CreateInstance(&self, outer: Ref<IUnknown>, riid: *const GUID, ppv: *mut *mut c_void) -> Result<()> {
        unsafe {
            if ppv.is_null() {
                return Err(E_POINTER.into());
            }
            *ppv = core::ptr::null_mut();
            if outer.is_some() {
                return Err(CLASS_E_NOAGGREGATION.into());
            }
            let act: IMFActivate = Activator::new()?.into();
            act.query(riid, ppv).ok()
        }
    }
    fn LockServer(&self, _: BOOL) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------- config from the engine

/// What the engine passed: the name suffix, its user's SID and session, and where they were found.
#[derive(Clone)]
struct Cfg {
    suffix: String,
    sid: String,
    session: u32,
    force_cpu: bool,
    /// Report a custom allocator and make GPU samples on our own device (Frame Server's gives system memory only).
    own_alloc: bool,
    /// Which shared textures (ATTR_OWN_ALLOC): 1 legacy shared without a mutex, 2 legacy shared with a keyed mutex,
    /// 3 NT handle with a keyed mutex (our own sample pool).
    own_mode: u32,
    d3d_aware: bool,
    via: &'static str,
}

unsafe fn get_string(a: &IMFAttributes, key: &GUID) -> Option<String> {
    unsafe {
        let mut p = PWSTR::null();
        let mut n = 0u32;
        a.GetAllocatedString(key, &mut p, &mut n).ok()?;
        let s = p.to_string().ok();
        CoTaskMemFree(Some(p.0 as *const c_void));
        s
    }
}

/// The engine's config from the activator's attributes (a Session camera), else from the config file (the installed
/// System camera; `a` None reads the file only).
unsafe fn read_cfg(a: Option<&IMFAttributes>) -> Option<Cfg> {
    unsafe {
        let from_attrs = || -> Option<Cfg> {
            let a = a?;
            Some(Cfg {
                suffix: get_string(a, &GUID::from_u128(ATTR_SUFFIX))?,
                sid: get_string(a, &GUID::from_u128(ATTR_SID))?,
                session: a.GetUINT32(&GUID::from_u128(ATTR_SESSION)).ok()?,
                force_cpu: a.GetUINT32(&GUID::from_u128(ATTR_FORCE_CPU)).unwrap_or(0) != 0,
                own_alloc: a.GetUINT32(&GUID::from_u128(ATTR_OWN_ALLOC)).unwrap_or(0) != 0,
                own_mode: a.GetUINT32(&GUID::from_u128(ATTR_OWN_ALLOC)).unwrap_or(0),
                d3d_aware: a.GetUINT32(&GUID::from_u128(ATTR_D3D_AWARE)).unwrap_or(0) == 1,
                via: "virtual camera attributes",
            })
        };
        // The installed (System-lifetime) camera carries no attributes from the engine: its config file instead.
        let from_file = || -> Option<Cfg> {
            let p = cfg_path();
            let text = std::fs::read_to_string(&p).map_err(|e| log(&format!("config file {}: {e} (is vcamctl run up?)", p.display()))).ok()?;
            let Some(e) = EngineCfg::parse(&text) else {
                log(&format!("config file {}: incomplete or malformed", p.display()));
                return None;
            };
            Some(Cfg {
                suffix: e.suffix,
                sid: e.sid,
                session: e.session,
                force_cpu: e.force_cpu,
                own_alloc: e.own_mode != 0,
                own_mode: e.own_mode,
                d3d_aware: e.d3d_aware,
                via: "config file",
            })
        };
        let c = from_attrs().or_else(from_file)?;
        if !is_suffix(&c.suffix) || !is_sid(&c.sid) {
            log(&format!("config via {} rejected: suffix {:?}, sid {:?}", c.via, c.suffix, c.sid));
            return None;
        }
        Some(c)
    }
}

/// Every attribute's key and type (and value for numbers and strings) to the log: what reached the activator.
unsafe fn dump(a: &IMFAttributes, what: &str) {
    unsafe {
        let n = a.GetCount().unwrap_or(0);
        let mut out = format!("{what}: {n} attributes");
        for i in 0..n {
            let mut k = GUID::zeroed();
            if a.GetItemByIndex(i, &mut k, None).is_err() {
                continue;
            }
            let v = match a.GetItemType(&k) {
                Ok(MF_ATTRIBUTE_UINT32) => a.GetUINT32(&k).map(|v| v.to_string()).unwrap_or_default(),
                Ok(MF_ATTRIBUTE_UINT64) => a.GetUINT64(&k).map(|v| v.to_string()).unwrap_or_default(),
                Ok(MF_ATTRIBUTE_STRING) => format!("{:?}", get_string(a, &k).unwrap_or_default()),
                Ok(MF_ATTRIBUTE_GUID) => a.GetGUID(&k).map(|v| format!("{v:?}")).unwrap_or_default(),
                Ok(t) => format!("type {}", t.0),
                Err(_) => "?".into(),
            };
            out += &format!("; {k:?}={v}");
        }
        log(&out);
    }
}

// ---------------------------------------------------------------- activator

#[implement(IMFActivate)]
pub struct Activator {
    attrs: IMFAttributes,
    source: Mutex<Option<IMFMediaSource>>,
}

impl Activator {
    fn new() -> Result<Activator> {
        unsafe {
            let mut a = None;
            MFCreateAttributes(&mut a, 8)?;
            let a = a.unwrap();
            a.SetUINT32(&MF_VIRTUALCAMERA_PROVIDE_ASSOCIATED_CAMERA_SOURCES, 1)?;
            a.SetGUID(&MFT_TRANSFORM_CLSID_Attribute, &GUID::from_u128(CLSID_VCAM))?;
            log(&format!("activator created; command line: {}", windows::Win32::System::Environment::GetCommandLineW().to_string().unwrap_or_default()));
            Ok(Activator { attrs: a, source: Mutex::new(None) })
        }
    }
}

impl IMFActivate_Impl for Activator_Impl {
    fn ActivateObject(&self, riid: *const GUID, ppv: *mut *mut c_void) -> Result<()> {
        unsafe {
            if ppv.is_null() {
                return Err(E_POINTER.into());
            }
            *ppv = core::ptr::null_mut();
            let mut s = self.source.lock().unwrap();
            // A source Frame Server already shut down answers MF_E_SHUTDOWN: make a fresh one for the next client.
            if s.as_ref().is_some_and(|x| x.GetCharacteristics().is_err()) {
                log("cached source was shut down: creating a new one");
                *s = None;
            }
            if s.is_none() {
                dump(&self.attrs, "ActivateObject");
                *s = Some(logged("create media source", MediaSource::create(&self.attrs))?);
            }
            logged(&format!("ActivateObject QueryInterface {:?}", *riid), s.as_ref().unwrap().query(riid, ppv).ok())
        }
    }
    fn ShutdownObject(&self) -> Result<()> {
        log("ShutdownObject");
        if let Some(s) = self.source.lock().unwrap().take() {
            unsafe {
                let _ = s.Shutdown();
            }
        }
        Ok(())
    }
    fn DetachObject(&self) -> Result<()> {
        log("DetachObject");
        *self.source.lock().unwrap() = None;
        Ok(())
    }
}

// IMFAttributes on the activator, source and stream: every call goes to the inner attribute store, through its vtable.
macro_rules! vt {
    ($s:expr) => {
        Interface::vtable(&$s.attrs)
    };
}
// Frame Server reads IMFAttributes off the source and stream objects themselves (VCamSample implements it on both).
macro_rules! attrs_impl {
    ($t:ty) => {
        impl IMFAttributes_Impl for $t {
            fn GetItem(&self, k: *const GUID, v: *mut PROPVARIANT) -> Result<()> {
                unsafe { (vt!(self).GetItem)(self.attrs.as_raw(), k, v).ok() }
            }
            fn GetItemType(&self, k: *const GUID) -> Result<MF_ATTRIBUTE_TYPE> {
                let mut t = MF_ATTRIBUTE_TYPE::default();
                unsafe { (vt!(self).GetItemType)(self.attrs.as_raw(), k, &mut t).ok()? };
                Ok(t)
            }
            fn CompareItem(&self, k: *const GUID, v: *const PROPVARIANT) -> Result<BOOL> {
                let mut b = BOOL::default();
                unsafe { (vt!(self).CompareItem)(self.attrs.as_raw(), k, v, &mut b).ok()? };
                Ok(b)
            }
            fn Compare(&self, theirs: Ref<IMFAttributes>, t: MF_ATTRIBUTES_MATCH_TYPE) -> Result<BOOL> {
                let mut b = BOOL::default();
                let p = theirs.as_ref().map_or(core::ptr::null_mut(), |x| x.as_raw());
                unsafe { (vt!(self).Compare)(self.attrs.as_raw(), p, t, &mut b).ok()? };
                Ok(b)
            }
            fn GetUINT32(&self, k: *const GUID) -> Result<u32> {
                let mut v = 0;
                unsafe { (vt!(self).GetUINT32)(self.attrs.as_raw(), k, &mut v).ok()? };
                Ok(v)
            }
            fn GetUINT64(&self, k: *const GUID) -> Result<u64> {
                let mut v = 0;
                unsafe { (vt!(self).GetUINT64)(self.attrs.as_raw(), k, &mut v).ok()? };
                Ok(v)
            }
            fn GetDouble(&self, k: *const GUID) -> Result<f64> {
                let mut v = 0.0;
                unsafe { (vt!(self).GetDouble)(self.attrs.as_raw(), k, &mut v).ok()? };
                Ok(v)
            }
            fn GetGUID(&self, k: *const GUID) -> Result<GUID> {
                let mut v = GUID::zeroed();
                unsafe { (vt!(self).GetGUID)(self.attrs.as_raw(), k, &mut v).ok()? };
                Ok(v)
            }
            fn GetStringLength(&self, k: *const GUID) -> Result<u32> {
                let mut v = 0;
                unsafe { (vt!(self).GetStringLength)(self.attrs.as_raw(), k, &mut v).ok()? };
                Ok(v)
            }
            fn GetString(&self, k: *const GUID, buf: PWSTR, n: u32, len: *mut u32) -> Result<()> {
                unsafe { (vt!(self).GetString)(self.attrs.as_raw(), k, buf, n, len).ok() }
            }
            fn GetAllocatedString(&self, k: *const GUID, p: *mut PWSTR, len: *mut u32) -> Result<()> {
                unsafe { (vt!(self).GetAllocatedString)(self.attrs.as_raw(), k, p, len).ok() }
            }
            fn GetBlobSize(&self, k: *const GUID) -> Result<u32> {
                let mut v = 0;
                unsafe { (vt!(self).GetBlobSize)(self.attrs.as_raw(), k, &mut v).ok()? };
                Ok(v)
            }
            fn GetBlob(&self, k: *const GUID, buf: *mut u8, n: u32, len: *mut u32) -> Result<()> {
                unsafe { (vt!(self).GetBlob)(self.attrs.as_raw(), k, buf, n, len).ok() }
            }
            fn GetAllocatedBlob(&self, k: *const GUID, p: *mut *mut u8, len: *mut u32) -> Result<()> {
                unsafe { (vt!(self).GetAllocatedBlob)(self.attrs.as_raw(), k, p, len).ok() }
            }
            fn GetUnknown(&self, k: *const GUID, riid: *const GUID, ppv: *mut *mut c_void) -> Result<()> {
                unsafe { (vt!(self).GetUnknown)(self.attrs.as_raw(), k, riid, ppv).ok() }
            }
            fn SetItem(&self, k: *const GUID, v: *const PROPVARIANT) -> Result<()> {
                unsafe { (vt!(self).SetItem)(self.attrs.as_raw(), k, v).ok() }
            }
            fn DeleteItem(&self, k: *const GUID) -> Result<()> {
                unsafe { (vt!(self).DeleteItem)(self.attrs.as_raw(), k).ok() }
            }
            fn DeleteAllItems(&self) -> Result<()> {
                unsafe { (vt!(self).DeleteAllItems)(self.attrs.as_raw()).ok() }
            }
            fn SetUINT32(&self, k: *const GUID, v: u32) -> Result<()> {
                unsafe { (vt!(self).SetUINT32)(self.attrs.as_raw(), k, v).ok() }
            }
            fn SetUINT64(&self, k: *const GUID, v: u64) -> Result<()> {
                unsafe { (vt!(self).SetUINT64)(self.attrs.as_raw(), k, v).ok() }
            }
            fn SetDouble(&self, k: *const GUID, v: f64) -> Result<()> {
                unsafe { (vt!(self).SetDouble)(self.attrs.as_raw(), k, v).ok() }
            }
            fn SetGUID(&self, k: *const GUID, v: *const GUID) -> Result<()> {
                unsafe { (vt!(self).SetGUID)(self.attrs.as_raw(), k, v).ok() }
            }
            fn SetString(&self, k: *const GUID, v: &PCWSTR) -> Result<()> {
                unsafe { (vt!(self).SetString)(self.attrs.as_raw(), k, *v).ok() }
            }
            fn SetBlob(&self, k: *const GUID, buf: *const u8, n: u32) -> Result<()> {
                unsafe { (vt!(self).SetBlob)(self.attrs.as_raw(), k, buf, n).ok() }
            }
            fn SetUnknown(&self, k: *const GUID, u: Ref<IUnknown>) -> Result<()> {
                let p = u.as_ref().map_or(core::ptr::null_mut(), |x| x.as_raw());
                unsafe { (vt!(self).SetUnknown)(self.attrs.as_raw(), k, p).ok() }
            }
            fn LockStore(&self) -> Result<()> {
                unsafe { (vt!(self).LockStore)(self.attrs.as_raw()).ok() }
            }
            fn UnlockStore(&self) -> Result<()> {
                unsafe { (vt!(self).UnlockStore)(self.attrs.as_raw()).ok() }
            }
            fn GetCount(&self) -> Result<u32> {
                let mut v = 0;
                unsafe { (vt!(self).GetCount)(self.attrs.as_raw(), &mut v).ok()? };
                Ok(v)
            }
            fn GetItemByIndex(&self, i: u32, k: *mut GUID, v: *mut PROPVARIANT) -> Result<()> {
                unsafe { (vt!(self).GetItemByIndex)(self.attrs.as_raw(), i, k, v).ok() }
            }
            fn CopyAllItems(&self, dest: Ref<IMFAttributes>) -> Result<()> {
                let p = dest.as_ref().map_or(core::ptr::null_mut(), |x| x.as_raw());
                unsafe { (vt!(self).CopyAllItems)(self.attrs.as_raw(), p).ok() }
            }
        }
    };
}
attrs_impl!(Activator_Impl);
attrs_impl!(MediaSource_Impl);
attrs_impl!(MediaStream_Impl);

// ---------------------------------------------------------------- media source

#[implement(IMFMediaSourceEx, IMFGetService, IKsControl, IMFSampleAllocatorControl, IMFAttributes)]
pub struct MediaSource {
    queue: IMFMediaEventQueue,
    attrs: IMFAttributes,
    descriptor: IMFPresentationDescriptor,
    stream: Mutex<Option<ComObject<MediaStream>>>,
    lock: Mutex<()>,
    /// Fixed at creation, so GetAllocatorUsage answers without a lock.
    own_alloc: bool,
    asked: AtomicBool,
}

impl MediaSource {
    unsafe fn create(act: &IMFAttributes) -> Result<IMFMediaSource> {
        unsafe {
            let mut a = None;
            MFCreateAttributes(&mut a, 8)?;
            let attrs = a.unwrap();
            act.CopyAllItems(&attrs)?;
            for k in [ATTR_SUFFIX, ATTR_SID, ATTR_SESSION, ATTR_FORCE_CPU, ATTR_D3D_AWARE, ATTR_OWN_ALLOC] {
                let _ = attrs.DeleteItem(&GUID::from_u128(k)); // apps can read source attributes; keep the engine's to us
            }
            let cfg = read_cfg(Some(act));
            // Frame Server gives its D3D manager to Device MFTs that report this; it may gate SetD3DManager the same way.
            if cfg.as_ref().is_some_and(|c| c.d3d_aware) {
                attrs.SetUINT32(&MF_SA_D3D11_AWARE, 1)?;
                log("source reports MF_SA_D3D11_AWARE (on the source's attributes, not the stream's)");
            }
            let coll = MFCreateSensorProfileCollection()?;
            let p = MFCreateSensorProfile(&KSCAMERAPROFILE_Legacy, 0, PCWSTR::null())?;
            p.AddProfileFilter(0, w!("((RES==;FRT<=30,1;SUT==))"))?;
            coll.AddProfile(&p)?;
            attrs.SetUnknown(&MF_DEVICEMFT_SENSORPROFILE_COLLECTION, &coll)?;

            match &cfg {
                Some(c) => log(&format!("config via {}: suffix {}, session {}, sid {}, force_cpu {}, own_alloc {} (mode {})", c.via, c.suffix, c.session, c.sid, c.force_cpu, c.own_alloc, c.own_mode)),
                None => log("no usable config from the engine (virtual camera attributes or config file): stream start will fail"),
            }
            // Without a config yet (the app came before vcamctl run), assume run's default, which Start then checks.
            let own_alloc = cfg.as_ref().map_or(DEFAULT_OWN_MODE != 0, |c| c.own_alloc);
            if own_alloc {
                log("own allocator on: GetAllocatorUsage will answer custom if Frame Server asks");
            }
            let stream = ComObject::new(MediaStream::new(cfg, own_alloc)?);
            let sd = stream.descriptor.clone();
            let descriptor = MFCreatePresentationDescriptor(Some(&[Some(sd)]))?;
            let src = ComObject::new(MediaSource {
                queue: MFCreateEventQueue()?,
                attrs,
                descriptor,
                stream: Mutex::new(Some(stream.clone())),
                lock: Mutex::new(()),
                own_alloc,
                asked: AtomicBool::new(false),
            });
            let i: IMFMediaSource = src.to_interface::<IMFMediaSourceEx>().into();
            *stream.source.lock().unwrap() = Some(i.clone());
            // Frame Server makes a source to probe the camera at registration and another when an app opens it.
            static MADE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
            log(&format!("media source created (#{} in this process)", MADE.fetch_add(1, Ordering::Relaxed) + 1));
            Ok(i)
        }
    }

    fn stream(&self) -> Result<ComObject<MediaStream>> {
        self.stream.lock().unwrap().clone().ok_or_else(|| MF_E_SHUTDOWN.into())
    }
}

impl MediaSource {
    unsafe fn start_inner(&self, pd: Ref<IMFPresentationDescriptor>, fmt: *const GUID, _pos: *const PROPVARIANT) -> Result<()> {
        unsafe {
            let _g = self.lock.lock().unwrap();
            if !fmt.is_null() && *fmt != GUID::zeroed() {
                return Err(E_INVALIDARG.into());
            }
            let pd = pd.ok()?;
            let stream = self.stream()?;
            let n = pd.GetStreamDescriptorCount()?;
            for i in 0..n {
                let mut selected = BOOL::default();
                let mut desc = None;
                pd.GetStreamDescriptorByIndex(i, &mut selected, &mut desc)?;
                let desc = desc.ok_or(Error::from(E_POINTER))?;
                if selected.as_bool() {
                    self.descriptor.SelectStream(0)?;
                    let was_running = stream.running();
                    let unk: IUnknown = stream.to_interface();
                    let met = if was_running { MEUpdatedStream } else { MENewStream };
                    self.queue.QueueEventParamUnk(met.0 as u32, &GUID::zeroed(), S_OK, &unk)?;
                    let ty = desc.GetMediaTypeHandler()?.GetCurrentMediaType()?;
                    stream.start(&ty)?;
                } else {
                    self.descriptor.DeselectStream(0)?;
                    stream.stop()?;
                }
            }
            let t = PROPVARIANT::from(MFGetSystemTime());
            self.queue.QueueEventParamVar(MESourceStarted.0 as u32, &GUID::zeroed(), S_OK, &t)
        }
    }
}

impl IMFMediaEventGenerator_Impl for MediaSource_Impl {
    fn GetEvent(&self, flags: MEDIA_EVENT_GENERATOR_GET_EVENT_FLAGS) -> Result<IMFMediaEvent> {
        unsafe { self.queue.GetEvent(flags.0) }
    }
    fn BeginGetEvent(&self, cb: Ref<IMFAsyncCallback>, state: Ref<IUnknown>) -> Result<()> {
        unsafe { self.queue.BeginGetEvent(cb.as_ref(), state.as_ref()) }
    }
    fn EndGetEvent(&self, r: Ref<IMFAsyncResult>) -> Result<IMFMediaEvent> {
        unsafe { self.queue.EndGetEvent(r.as_ref()) }
    }
    fn QueueEvent(&self, met: u32, ext: *const GUID, hr: HRESULT, v: *const PROPVARIANT) -> Result<()> {
        unsafe { self.queue.QueueEventParamVar(met, ext, hr, v) }
    }
}

impl IMFMediaSource_Impl for MediaSource_Impl {
    fn GetCharacteristics(&self) -> Result<u32> {
        self.stream()?;
        Ok(MFMEDIASOURCE_IS_LIVE.0 as u32)
    }
    fn CreatePresentationDescriptor(&self) -> Result<IMFPresentationDescriptor> {
        self.stream()?;
        unsafe { self.descriptor.Clone() }
    }
    fn Start(&self, pd: Ref<IMFPresentationDescriptor>, fmt: *const GUID, pos: *const PROPVARIANT) -> Result<()> {
        log("source Start");
        logged("source Start", unsafe { self.start_inner(pd, fmt, pos) })
    }
    fn Stop(&self) -> Result<()> {
        unsafe {
            let _g = self.lock.lock().unwrap();
            self.stream()?.stop()?;
            let _ = self.descriptor.DeselectStream(0);
            let t = PROPVARIANT::from(MFGetSystemTime());
            self.queue.QueueEventParamVar(MESourceStopped.0 as u32, &GUID::zeroed(), S_OK, &t)
        }
    }
    fn Pause(&self) -> Result<()> {
        Err(MF_E_INVALID_STATE_TRANSITION.into())
    }
    fn Shutdown(&self) -> Result<()> {
        unsafe {
            let _g = self.lock.lock().unwrap();
            log("source Shutdown");
            let _ = self.queue.Shutdown();
            if let Some(s) = self.stream.lock().unwrap().take() {
                s.shutdown();
            }
            Ok(())
        }
    }
}

impl IMFMediaSourceEx_Impl for MediaSource_Impl {
    fn GetSourceAttributes(&self) -> Result<IMFAttributes> {
        self.stream()?;
        Ok(self.attrs.clone())
    }
    fn GetStreamAttributes(&self, id: u32) -> Result<IMFAttributes> {
        if id != 0 {
            return Err(E_INVALIDARG.into());
        }
        Ok(self.stream()?.attrs.clone())
    }
    fn SetD3DManager(&self, m: Ref<IUnknown>) -> Result<()> {
        log(&format!("SetD3DManager called (manager {})", if m.is_some() { "given" } else { "null" }));
        let s = self.stream()?;
        logged(
            "SetD3DManager",
            match m.as_ref() {
                Some(m) => m.cast().and_then(|m| s.set_manager(Some(m))),
                None => s.set_manager(None),
            },
        )
    }
}

impl IMFGetService_Impl for MediaSource_Impl {
    fn GetService(&self, s: *const GUID, iid: *const GUID, _ppv: *mut *mut c_void) -> Result<()> {
        unsafe { log(&format!("GetService {:?} {:?}: not supported", s.as_ref(), iid.as_ref())) };
        Err(MF_E_UNSUPPORTED_SERVICE.into())
    }
}

impl IMFSampleAllocatorControl_Impl for MediaSource_Impl {
    fn SetDefaultAllocator(&self, id: u32, alloc: Ref<IUnknown>) -> Result<()> {
        if id != 0 {
            return Err(E_INVALIDARG.into());
        }
        logged("SetDefaultAllocator", alloc.ok().and_then(|a| a.cast()).and_then(|a| self.stream()?.set_allocator(a)))
    }
    fn GetAllocatorUsage(&self, id: u32, input: *mut u32, usage: *mut MFSampleAllocatorUsage) -> Result<()> {
        if input.is_null() || usage.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            *input = id;
            if self.own_alloc && !self.asked.swap(true, Ordering::Relaxed) {
                log("GetAllocatorUsage called: answered custom (own GPU allocator)");
            }
            *usage = if self.own_alloc { MFSampleAllocatorUsage_UsesCustomAllocator } else { MFSampleAllocatorUsage_UsesProvidedAllocator };
        }
        Ok(())
    }
}

fn not_found() -> Error {
    ERROR_SET_NOT_FOUND.to_hresult().into()
}
impl IKsControl_Impl for MediaSource_Impl {
    fn KsProperty(&self, _: *const KSIDENTIFIER, _: u32, _: *mut c_void, _: u32, _: *mut u32) -> Result<()> {
        Err(not_found())
    }
    fn KsMethod(&self, _: *const KSIDENTIFIER, _: u32, _: *mut c_void, _: u32, _: *mut u32) -> Result<()> {
        Err(not_found())
    }
    fn KsEvent(&self, _: *const KSIDENTIFIER, _: u32, _: *mut c_void, _: u32, _: *mut u32) -> Result<()> {
        Err(not_found())
    }
}

// MF calls these objects from any thread (ThreadingModel Both); their COM fields are free-threaded MF/D3D objects and
// every mutable field sits behind a Mutex or an atomic.
unsafe impl Send for Activator {}
unsafe impl Sync for Activator {}
unsafe impl Send for MediaSource {}
unsafe impl Sync for MediaSource {}
unsafe impl Send for MediaStream {}
unsafe impl Sync for MediaStream {}

// ---------------------------------------------------------------- media stream

/// The shared objects for one streaming session (created on stream start, released on stop).
struct Transport {
    section: HANDLE,
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    frame_evt: HANDLE,
    start_evt: HANDLE,
    stop_evt: HANDLE,
    _dev: ID3D11Device,
    ctx: ID3D11DeviceContext,
    tex: Vec<ID3D11Texture2D>,
    tex_handles: Vec<HANDLE>,
    staging: ID3D11Texture2D,
    /// The ring opened on the device that owns the output samples (GPU path), opened on first use for that device.
    mgr_tex: Option<(ID3D11Device, Vec<ID3D11Texture2D>)>,
    /// Whether this stream's first delivered sample has been described in the log.
    first_logged: bool,
    /// gpu_done's event (own allocator only; auto-reset, made on first use) and how many copies it gave up waiting on.
    done_evt: HANDLE,
    done_late: u64,
    /// Per sample sent: engine stamp to the sample's hand-over to Frame Server (100 ns), for the stop line's tail.
    sent_lat: Vec<i64>,
    /// The ring could not be opened on the sample's device (another adapter?): use the CPU copy for this stream.
    gpu_off: bool,
}

impl Transport {
    fn hdr(&self) -> &Header {
        unsafe { &*(self.view.Value as *const Header) }
    }

    unsafe fn create(c: &Cfg) -> Result<Transport> {
        unsafe {
            let sa = Sa::for_user(&c.sid, true)?;
            let wname = |s: String| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
            let n = wname(name(&c.suffix, "section"));
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, Some(&sa.sa), PAGE_READWRITE, 0, SECTION_BYTES as u32, PCWSTR(n.as_ptr()))?;
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = CloseHandle(section);
                return e(E_ACCESSDENIED, "section already exists (create-new)");
            }
            let view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, SECTION_BYTES);
            if view.Value.is_null() {
                let _ = CloseHandle(section);
                return e(E_FAIL, "MapViewOfFile");
            }
            let mut g = Guard(vec![section], Some(view));
            let n = wname(name(&c.suffix, "frame"));
            let frame_evt = CreateEventW(Some(&sa.sa), false, false, PCWSTR(n.as_ptr()))?;
            g.0.push(frame_evt);
            let open_evt = |what: &str| {
                let n = wname(name(&c.suffix, what));
                OpenEventW(EVENT_MODIFY_STATE, false, PCWSTR(n.as_ptr()))
            };
            let restricted = IsTokenRestricted(HANDLE(-4isize as *mut c_void)).is_ok(); // -4: GetCurrentProcessToken()
            let start_evt = open_evt("start").map_err(|er| Error::new(er.code(), format!("engine Start event not opened (token restricted: {restricted}): {er}")))?;
            g.0.push(start_evt);
            let stop_evt = open_evt("stop").map_err(|er| Error::new(er.code(), format!("engine Stop event not opened (token restricted: {restricted}): {er}")))?;
            g.0.push(stop_evt);

            let mut dev = None;
            let mut ctx = None;
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                Some(&[D3D_FEATURE_LEVEL_11_1]),
                D3D11_SDK_VERSION,
                Some(&mut dev),
                None,
                Some(&mut ctx),
            )?;
            let (dev, ctx) = (dev.unwrap(), ctx.unwrap());
            let mut td = D3D11_TEXTURE2D_DESC {
                Width: W,
                Height: H,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX.0) as u32,
            };
            let (mut tex, mut tex_handles) = (vec![], vec![]);
            for i in 0..RING {
                let mut t = None;
                dev.CreateTexture2D(&td, None, Some(&mut t))?;
                let t = t.unwrap();
                let n = wname(tex_name(&c.suffix, i));
                let h = t.cast::<IDXGIResource1>()?.CreateSharedHandle(Some(&sa.sa), (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, PCWSTR(n.as_ptr()))?;
                g.0.push(h);
                tex.push(t);
                tex_handles.push(h);
            }
            td.Usage = D3D11_USAGE_STAGING;
            td.BindFlags = 0;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            td.MiscFlags = 0;
            let mut staging = None;
            dev.CreateTexture2D(&td, None, Some(&mut staging))?;

            // The Transport owns the handles and view from here.
            g.0.clear();
            g.1 = None;
            let t = Transport { section, view, frame_evt, start_evt, stop_evt, _dev: dev, ctx, tex, tex_handles, staging: staging.unwrap(), mgr_tex: None, first_logged: false, done_evt: HANDLE::default(), done_late: 0, gpu_off: false, sent_lat: vec![] };
            let h = t.hdr();
            h.version.store(VERSION, Ordering::Relaxed);
            h.width.store(W, Ordering::Relaxed);
            h.height.store(H, Ordering::Relaxed);
            h.service_pid.store(std::process::id(), Ordering::Relaxed);
            h.magic.store(MAGIC, Ordering::Release); // last: the engine checks it before anything else
            log(&format!(
                "transport created for session {} (section, frame event, {RING} NV12 textures); token restricted: {restricted}; our adapter LUID {:?}",
                c.session,
                luid(&t._dev)
            ));
            Ok(t)
        }
    }
}

/// Closes what Transport::create opened if it fails part way (a leaked named section would block every retry).
struct Guard(Vec<HANDLE>, Option<MEMORY_MAPPED_VIEW_ADDRESS>);
impl Drop for Guard {
    fn drop(&mut self) {
        unsafe {
            if let Some(v) = self.1 {
                let _ = UnmapViewOfFile(v);
            }
            for h in &self.0 {
                if !h.is_invalid() {
                    let _ = CloseHandle(*h);
                }
            }
        }
    }
}

impl Drop for Transport {
    fn drop(&mut self) {
        unsafe {
            if !self.stop_evt.is_invalid() {
                let _ = SetEvent(self.stop_evt);
            }
            for h in self.tex_handles.drain(..).chain([self.frame_evt, self.start_evt, self.stop_evt, self.done_evt]) {
                if !h.is_invalid() {
                    let _ = CloseHandle(h);
                }
            }
            let _ = UnmapViewOfFile(self.view);
            let _ = CloseHandle(self.section);
            log("transport released (engine Stop signalled)");
        }
    }
}

struct State {
    running: bool,
    cfg: Option<Cfg>,
    allocator: Option<IMFVideoSampleAllocatorEx>,
    manager: Option<(IMFDXGIDeviceManager, HANDLE)>,
    transport: Option<Transport>,
    pending: VecDeque<Option<IUnknown>>,
    last_sent: u64,
    /// Deliver failures in a row, and whether the stream is paused (Frame Server pauses a shared stream).
    fails: u32,
    /// The stream's media type while running (the allocator is re-initialised with it on a manager change).
    ty: Option<IMFMediaType>,
    paused: bool,
    waiter: Option<(std::thread::JoinHandle<()>, HANDLE)>,
    /// Streaming sessions started on this stream (Frame Server asks GetAllocatorUsage once per source, not per session).
    starts: u32,
    /// RequestSample calls this session.
    requests: u64,
}

/// COM pointers here are free-threaded MF/D3D objects; all access goes through the mutex.
struct Shared {
    st: Mutex<State>,
    queue: IMFMediaEventQueue,
    shut: AtomicBool,
    /// Own GPU allocator: fixed when the source is made (GetAllocatorUsage's answer), whatever config comes later.
    own: bool,
}
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

#[implement(IMFMediaStream2, IKsControl, IMFAttributes)]
pub struct MediaStream {
    attrs: IMFAttributes,
    descriptor: IMFStreamDescriptor,
    source: Mutex<Option<IMFMediaSource>>,
    sh: Arc<Shared>,
}

impl MediaStream {
    fn new(cfg: Option<Cfg>, own: bool) -> Result<MediaStream> {
        unsafe {
            let mut a = None;
            MFCreateAttributes(&mut a, 8)?;
            let attrs = a.unwrap();
            attrs.SetGUID(&MF_DEVICESTREAM_STREAM_CATEGORY, &PINNAME_VIDEO_CAPTURE)?;
            attrs.SetUINT32(&MF_DEVICESTREAM_STREAM_ID, 0)?;
            attrs.SetUINT32(&MF_DEVICESTREAM_FRAMESERVER_SHARED, 1)?;
            attrs.SetUINT32(&MF_DEVICESTREAM_ATTRIBUTE_FRAMESOURCE_TYPES, MFFrameSourceTypes_Color.0 as u32)?;
            let t = MFCreateMediaType()?;
            t.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            t.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12)?;
            t.SetUINT64(&MF_MT_FRAME_SIZE, ((W as u64) << 32) | H as u64)?;
            t.SetUINT64(&MF_MT_FRAME_RATE, (30u64 << 32) | 1)?;
            t.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, (1u64 << 32) | 1)?;
            t.SetUINT32(&MF_MT_DEFAULT_STRIDE, W)?;
            t.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
            t.SetUINT32(&MF_MT_ALL_SAMPLES_INDEPENDENT, 1)?;
            t.SetUINT32(&MF_MT_AVG_BITRATE, W * H * 3 / 2 * 8 * 30)?;
            let descriptor = MFCreateStreamDescriptor(0, &[Some(t.clone())])?;
            descriptor.GetMediaTypeHandler()?.SetCurrentMediaType(&t)?;
            Ok(MediaStream {
                attrs,
                descriptor,
                source: Mutex::new(None),
                sh: Arc::new(Shared {
                    own,
                    st: Mutex::new(State {
                        running: false,
                        cfg,
                        allocator: None,
                        manager: None,
                        transport: None,
                        pending: VecDeque::new(),
                        last_sent: 0,
                        fails: 0,
                        starts: 0,
                        requests: 0,
                        ty: None,
                        paused: false,
                        waiter: None,
                    }),
                    queue: MFCreateEventQueue()?,
                    shut: AtomicBool::new(false),
                }),
            })
        }
    }

    fn running(&self) -> bool {
        self.sh.st.lock().unwrap().running
    }

    fn set_allocator(&self, a: IMFVideoSampleAllocatorEx) -> Result<()> {
        let mut st = self.sh.st.lock().unwrap();
        if self.sh.own {
            log("allocator offered by Frame Server: ignored (own GPU allocator)");
            return Ok(());
        }
        if let Some((m, _)) = &st.manager {
            unsafe { a.SetDirectXManager(m)? };
        }
        st.allocator = Some(a);
        log("allocator set (SetDefaultAllocator: Frame Server's; it does not say whether it holds a D3D manager)");
        Ok(())
    }

    fn set_manager(&self, m: Option<IMFDXGIDeviceManager>) -> Result<()> {
        let mut st = self.sh.st.lock().unwrap();
        if self.sh.own {
            // Our allocator and manager must stay on the ring's device: another manager would move the samples.
            log(&format!("D3D manager offered by Frame Server ({}): ignored (own GPU allocator)", if m.is_some() { "a manager" } else { "null" }));
            return Ok(());
        }
        // The engine can force system-memory samples (vcamctl run --cpu) to exercise the CPU copy path.
        let m = m.filter(|_| !st.cfg.as_ref().is_some_and(|c| c.force_cpu));
        unsafe {
            if let Some(a) = &st.allocator {
                // Frame Server's allocator may refuse a null manager: only clear one we set.
                if m.is_some() || st.manager.is_some() {
                    a.SetDirectXManager(m.as_ref().map(|m| m.cast::<IUnknown>()).transpose()?.as_ref())?;
                }
            }
            if let Some((old, h)) = st.manager.take() {
                let _ = old.CloseDeviceHandle(h);
            }
            if let Some(m) = m {
                let h = m.OpenDeviceHandle()?;
                st.manager = Some((m, h));
            }
            // A manager that arrives after Start: the allocator must make its samples again on the new device.
            if st.running
                && let (Some(a), Some(ty)) = (&st.allocator, &st.ty)
            {
                let _ = a.UninitializeSampleAllocator();
                logged("InitializeSampleAllocator after a manager change", a.InitializeSampleAllocator(10, ty))?;
            }
        }
        if let Some(t) = st.transport.as_mut() {
            t.mgr_tex = None;
        }
        log(if st.manager.is_some() { "D3D manager set: GPU samples" } else { "no D3D manager: system-memory samples" });
        Ok(())
    }

    fn start(&self, ty: &IMFMediaType) -> Result<()> {
        let mut st = self.sh.st.lock().unwrap();
        unsafe {
            let own = self.sh.own;
            let alloc = match st.allocator.clone() {
                Some(a) => Some(a),
                None if own => None, // made below, on the transport's device
                None => return e(MF_E_NOT_INITIALIZED, "stream start: Frame Server gave no sample allocator"),
            };
            if !st.running {
                // The installed camera's source can outlive one vcamctl run: take this session's names from the file again.
                // A source made before vcamctl ran (no config then) takes it now too, if its flags match run's defaults.
                if st.cfg.as_ref().is_none_or(|c| c.via == "config file") {
                    let made = st.cfg.as_ref().map_or((DEFAULT_OWN_MODE, false), |c| (c.own_mode, c.d3d_aware));
                    match read_cfg(None) {
                        Some(c) if (c.own_mode, c.d3d_aware) != made => {
                            return e(MF_E_NOT_INITIALIZED, "the engine's experiment flags changed since this source was made: close and reopen the app");
                        }
                        Some(c) => {
                            if st.cfg.as_ref().is_none_or(|o| o.suffix != c.suffix) {
                                log(&format!("config file read at Start: suffix {}", c.suffix));
                            }
                            st.cfg = Some(c);
                        }
                        None => return e(MF_E_NOT_INITIALIZED, "no engine config: is vcamctl running?"),
                    }
                }
                let cfg = match st.cfg.clone() {
                    Some(c) => c,
                    None => return e(MF_E_NOT_INITIALIZED, "no engine config: is vcamctl running?"),
                };
                if let (false, Some(a)) = (own, &alloc) {
                    logged("InitializeSampleAllocator", a.InitializeSampleAllocator(10, ty))?;
                }
                // A previous session's objects can linger a moment after Stop (the engine closing its handles): retry.
                let mut tries = 0;
                let t = loop {
                    match Transport::create(&cfg) {
                        Ok(t) => break t,
                        Err(er) if tries < 20 => {
                            tries += 1;
                            if tries == 1 {
                                log(&format!("transport create failed, retrying for 1 s: {er}"));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(50));
                        }
                        Err(er) => {
                            log(&format!("transport create failed: {er}"));
                            if let (false, Some(a)) = (own, &alloc) {
                                let _ = a.UninitializeSampleAllocator();
                            }
                            return Err(er);
                        }
                    }
                };
                // Our allocator and D3D manager on the device that owns the ring: shared NV12 textures, and
                // deliver()'s manager path copies the ring slot into them on one device. Kept local until nothing
                // below can fail, so a failed Start leaves no half state (the Transport's drop signals the engine's
                // Stop, which it takes as a no-op with nothing open).
                let mode = cfg.own_mode;
                let own_objs = if own { Some(logged("own GPU allocator", own_allocator(&t, ty, mode))?) } else { None };
                let frame_evt = t.frame_evt;
                // The waiter: one thread blocked on the engine's frame event (or quit); no timer, no polling.
                // Everything fallible comes before the transport is stored, so a failed Start leaves no state behind.
                let quit = CreateEventW(None, true, false, None)?;
                if let Err(er) = SetEvent(t.start_evt) {
                    let _ = CloseHandle(quit);
                    return Err(er);
                }
                st.ty = Some(ty.clone());
                st.transport = Some(t);
                st.last_sent = 0;
                st.fails = 0;
                st.requests = 0;
                let sh = self.sh.clone();
                let (fe, q) = (frame_evt.0 as usize, quit.0 as usize);
                let j = std::thread::spawn(move || {
                    let hs = [HANDLE(fe as *mut c_void), HANDLE(q as *mut c_void)];
                    loop {
                        let r = WaitForMultipleObjects(&hs, false, INFINITE);
                        if r != WAIT_OBJECT_0 {
                            break;
                        }
                        let mut st = sh.st.lock().unwrap();
                        deliver_pending(&sh, &mut st);
                    }
                });
                st.waiter = Some((j, quit));
                if let Some((a, m, h)) = own_objs {
                    log("own GPU allocator: shared NV12 samples on our device");
                    st.allocator = Some(a);
                    st.manager = Some((m, h));
                }
                st.running = true;
                st.starts += 1;
                log(&format!("stream started: engine Start signalled (session #{} on this source, own allocator mode {})", st.starts, cfg.own_mode));
            }
            st.paused = false;
            self.sh.queue.QueueEventParamVar(MEStreamStarted.0 as u32, &GUID::zeroed(), S_OK, core::ptr::null())?;
        }
        Ok(())
    }

    fn stop(&self) -> Result<()> {
        let w = {
            let mut st = self.sh.st.lock().unwrap();
            st.running = false;
            st.paused = false;
            st.ty = None;
            st.pending.clear();
            st.waiter.take()
        };
        if let Some((j, quit)) = w {
            unsafe {
                let _ = SetEvent(quit);
                let _ = j.join();
                let _ = CloseHandle(quit);
            }
        }
        let mut st = self.sh.st.lock().unwrap();
        let own = self.sh.own;
        if let Some(t) = st.transport.take() {
            let h = t.hdr();
            log(&format!(
                "stream stopped: {} samples delivered ({} GPU, {} CPU) for {} requests, engine wrote {}; engine stamp to hand-over to Frame Server {}{}",
                h.read_count.load(Ordering::Relaxed),
                h.gpu_samples.load(Ordering::Relaxed),
                h.cpu_samples.load(Ordering::Relaxed),
                st.requests,
                h.write_seq.load(Ordering::Relaxed),
                {
                    let mut v = t.sent_lat.clone();
                    v.sort_unstable();
                    let at = |q: usize| v[(v.len() * q / 100).min(v.len() - 1)] as f64 / 1e4;
                    if v.is_empty() { "n/a".to_string() } else { format!("median {:.2} ms, p99 {:.2} ms, max {:.2} ms", at(50), at(99), at(100)) }
                },
                if own { format!(", sent before the GPU copy was known done {}", t.done_late) } else { String::new() }
            ));
            drop(t);
        }
        if let Some(a) = &st.allocator {
            unsafe {
                let _ = a.UninitializeSampleAllocator();
            }
        }
        // Our own allocator lives on this session's device: the next Start makes a new one.
        if self.sh.own {
            st.allocator = None;
            if let Some((m, h)) = st.manager.take() {
                unsafe {
                    let _ = m.CloseDeviceHandle(h);
                }
            }
        }
        unsafe { self.sh.queue.QueueEventParamVar(MEStreamStopped.0 as u32, &GUID::zeroed(), S_OK, core::ptr::null()) }
    }

    fn shutdown(&self) {
        let _ = self.stop();
        self.sh.shut.store(true, Ordering::SeqCst);
        unsafe {
            let _ = self.sh.queue.Shutdown();
        }
        *self.source.lock().unwrap() = None;
        let mut st = self.sh.st.lock().unwrap();
        if let Some((m, h)) = st.manager.take() {
            unsafe {
                let _ = m.CloseDeviceHandle(h);
            }
        }
        st.allocator = None;
    }
}

/// A sample allocator of our own with a D3D manager on the transport's device (multithread-protected, since Frame
/// Server's threads use the samples): NV12 textures that can be shared across processes.
unsafe fn own_allocator(t: &Transport, ty: &IMFMediaType, mode: u32) -> Result<(IMFVideoSampleAllocatorEx, IMFDXGIDeviceManager, HANDLE)> {
    if !(1..=4).contains(&mode) {
        return Err(Error::new(E_INVALIDARG, format!("own allocator mode {mode}: expected 1 to 4")));
    }
    unsafe {
        // Frame Server's threads use our samples and so our device: this is what makes that safe.
        let was = t._dev.cast::<ID3D11Multithread>()?.SetMultithreadProtected(true);
        log(&format!("own allocator: our device made multithread-protected (was {})", was.as_bool()));
        let (mut token, mut m) = (0u32, None);
        MFCreateDXGIDeviceManager(&mut token, &mut m)?;
        let m = m.ok_or(Error::from(E_UNEXPECTED))?;
        m.ResetDevice(&t._dev, token)?;
        let a: IMFVideoSampleAllocatorEx = if mode >= 3 {
            // MF's allocator cannot make NT-handle textures: a pool of our own (mode 4 without the keyed mutex).
            NtPool::create(&t._dev, mode == 3)?
        } else {
            let mut p = core::ptr::null_mut();
            MFCreateVideoSampleAllocatorEx(&IMFVideoSampleAllocatorEx::IID, &mut p)?;
            let a = IMFVideoSampleAllocatorEx::from_raw(p);
            a.SetDirectXManager(&m.cast::<IUnknown>()?)?;
            let mut at = None;
            MFCreateAttributes(&mut at, 3)?;
            let at = at.unwrap();
            at.SetUINT32(&MF_SA_D3D11_BINDFLAGS, D3D11_BIND_SHADER_RESOURCE.0 as u32)?;
            at.SetUINT32(if mode == 2 { &MF_SA_D3D11_SHARED } else { &MF_SA_D3D11_SHARED_WITHOUT_MUTEX }, 1)?;
            a.InitializeSampleAllocatorEx(4, 10, &at, ty)?;
            a
        };
        log(&format!("own allocator mode {mode}: {}", match mode {
            4 => "NT-handle shared NV12 textures, no mutex (our pool)",
            3 => "NT-handle shared NV12 textures with a keyed mutex (our pool)",
            2 => "legacy shared NV12 textures with a keyed mutex (MF_SA_D3D11_SHARED)",
            _ => "legacy shared NV12 textures, no mutex (MF_SA_D3D11_SHARED_WITHOUT_MUTEX)",
        }));
        let h = m.OpenDeviceHandle()?;
        Ok((a, m, h))
    }
}

/// Own-allocator modes 3 and 4: NV12 textures shared by NT handle, with a keyed mutex (3) or without (4), which MF's
/// allocator cannot make; one
/// sample each. A sample handed out is tracked (IMFTrackedSample): when its last reference goes, it comes back here.
#[implement(IMFVideoSampleAllocatorEx, IMFAsyncCallback)]
struct NtPool {
    free: Mutex<Vec<IMFSample>>,
    empty_logged: AtomicBool,
}

const NT_POOL: usize = 10;
// MF samples are free-threaded (as the other COM objects here); the Mutex guards the list.
unsafe impl Send for NtPool {}
unsafe impl Sync for NtPool {}

impl NtPool {
    unsafe fn create(dev: &ID3D11Device, keyed: bool) -> Result<IMFVideoSampleAllocatorEx> {
        unsafe {
            let td = D3D11_TEXTURE2D_DESC {
                Width: W,
                Height: H,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0
                    | if keyed { D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX.0 } else { D3D11_RESOURCE_MISC_SHARED.0 })
                    as u32,
            };
            let mut free = vec![];
            for _ in 0..NT_POOL {
                let mut tex = None;
                dev.CreateTexture2D(&td, None, Some(&mut tex))?;
                let tex = tex.ok_or(Error::from(E_UNEXPECTED))?;
                let buf = MFCreateDXGISurfaceBuffer(&ID3D11Texture2D::IID, &tex, 0, false)?;
                buf.SetCurrentLength(buf.cast::<IMF2DBuffer>()?.GetContiguousLength()?)?;
                let s = MFCreateVideoSampleFromSurface(None)?;
                s.AddBuffer(&buf)?;
                let _: IMFTrackedSample = s.cast()?; // fail Start here, clearly, if samples cannot be tracked
                free.push(s);
            }
            Ok(ComObject::new(NtPool { free: Mutex::new(free), empty_logged: AtomicBool::new(false) }).to_interface())
        }
    }
}

impl Drop for NtPool {
    fn drop(&mut self) {
        log(&format!("own pool released with {} of {NT_POOL} samples free", self.free.get_mut().map(|v| v.len()).unwrap_or(0)));
    }
}

impl IMFVideoSampleAllocator_Impl for NtPool_Impl {
    fn SetDirectXManager(&self, _m: Ref<IUnknown>) -> Result<()> {
        Ok(()) // the textures already live on our device
    }
    fn UninitializeSampleAllocator(&self) -> Result<()> {
        // Samples still out come back to a pool that is about to go; Frame Server may still hold the last few, and they
        // return later, so this is a snapshot, not a leak count (the pool's drop line says whether it was released).
        log(&format!("own pool: {} of {NT_POOL} samples free at uninitialize", self.free.lock().unwrap().len()));
        Ok(())
    }
    fn InitializeSampleAllocator(&self, _n: u32, _ty: Ref<IMFMediaType>) -> Result<()> {
        Ok(())
    }
    fn AllocateSample(&self) -> Result<IMFSample> {
        let Some(s) = self.free.lock().unwrap().pop() else {
            if !self.empty_logged.swap(true, Ordering::Relaxed) {
                log(&format!("own pool empty: all {NT_POOL} samples are out (logged once; the request waits for the next frame)"));
            }
            return Err(MF_E_SAMPLEALLOCATOR_EMPTY.into());
        };
        let cb: IMFAsyncCallback = self.to_object().to_interface();
        if let Err(er) = unsafe { s.cast::<IMFTrackedSample>().and_then(|t| t.SetAllocator(&cb, None)) } {
            self.free.lock().unwrap().push(s); // keep the pool whole
            return Err(er);
        }
        Ok(s)
    }
}

impl IMFVideoSampleAllocatorEx_Impl for NtPool_Impl {
    fn InitializeSampleAllocatorEx(&self, _a: u32, _b: u32, _at: Ref<IMFAttributes>, _ty: Ref<IMFMediaType>) -> Result<()> {
        Ok(())
    }
}

impl IMFAsyncCallback_Impl for NtPool_Impl {
    fn GetParameters(&self, _flags: *mut u32, _queue: *mut u32) -> Result<()> {
        Err(E_NOTIMPL.into())
    }
    fn Invoke(&self, r: Ref<IMFAsyncResult>) -> Result<()> {
        // The tracked sample's last reference went: it is free again.
        let s: IMFSample = unsafe { r.ok()?.GetObject()?.cast()? };
        unsafe {
            let _ = s.DeleteAllItems(); // drop the request token and last frame's attributes now, not at reuse
        }
        self.free.lock().unwrap().push(s);
        Ok(())
    }
}

/// Wait up to 10 ms for the work queued on our device so far to finish on the GPU. EnqueueSetEvent flushes and signals
/// once that work is done, so the thread sleeps in the kernel rather than polling (low power). A copy takes well under
/// 1 ms; the bound keeps a busy GPU from holding the stream lock.
unsafe fn gpu_done(t: &mut Transport, d: &ID3D11Device) {
    unsafe {
        if t.done_evt.is_invalid() {
            match CreateEventW(None, false, false, None) {
                Ok(h) => t.done_evt = h,
                Err(er) => {
                    t.done_late += 1;
                    if t.done_late % 100 == 1 {
                        log(&format!("GPU-done event not created ({er}): samples go out without waiting"));
                    }
                    return;
                }
            }
        }
        // A late signal from a frame that timed out must not release this one.
        let _ = ResetEvent(t.done_evt);
        if let Err(er) = d.cast::<IDXGIDevice2>().and_then(|x| x.EnqueueSetEvent(t.done_evt)) {
            t.done_late += 1;
            if t.done_late % 100 == 1 {
                log(&format!("EnqueueSetEvent failed ({er}): sample sent without waiting"));
            }
            return;
        }
        if WaitForSingleObject(t.done_evt, 10) != WAIT_OBJECT_0 {
            t.done_late += 1;
            if t.done_late % 100 == 1 {
                log(&format!("GPU copy not finished in 10 ms: sample sent anyway, may show a partial frame ({} so far)", t.done_late));
            }
        }
    }
}

/// Answer pending requests with the newest engine frame not yet sent: one frame per request, newest wins.
fn deliver_pending(sh: &Shared, st: &mut State) {
    while !st.pending.is_empty() && st.running && !st.paused {
        let Some(t) = st.transport.as_ref() else { return };
        let seq = t.hdr().write_seq.load(Ordering::Acquire);
        if seq == 0 || seq == st.last_sent {
            return;
        }
        let token = st.pending.pop_front().unwrap();
        let gap = seq.saturating_sub(st.last_sent + 1); // frames written since the last one sent, never sent
        t.hdr().newer_skips.fetch_add(gap, Ordering::Relaxed);
        match unsafe { deliver(sh, st, seq, token.clone()) } {
            Ok(()) => {
                st.last_sent = seq;
                st.fails = 0;
            }
            Err(er) => {
                // A missed keyed mutex or a device hiccup: keep the request and try again on the next frame. Only a
                // second of failures in a row ends the client's stream.
                st.fails += 1;
                if let Some(t) = st.transport.as_ref() {
                    t.hdr().deliver_fails.fetch_add(1, Ordering::Relaxed);
                }
                log(&format!("deliver failed ({} in a row): {er}", st.fails));
                st.last_sent = seq; // this frame is counted as failed; wait for the next engine frame
                if st.fails >= 30 {
                    unsafe {
                        let _ = sh.queue.QueueEventParamVar(MEError.0 as u32, &GUID::zeroed(), er.code(), core::ptr::null());
                    }
                } else {
                    st.pending.push_front(token);
                }
                return;
            }
        }
    }
}

unsafe fn deliver(sh: &Shared, st: &mut State, seq: u64, token: Option<IUnknown>) -> Result<()> {
    unsafe {
        let slot = ((seq - 1) % RING as u64) as usize;
        let alloc = st.allocator.clone().ok_or(Error::from(MF_E_NOT_INITIALIZED))?;
        let manager = st.manager.clone();
        let t = st.transport.as_mut().ok_or(Error::from(MF_E_SHUTDOWN))?;
        let time = t.hdr().slot_time[slot].load(Ordering::Acquire);
        let sample = alloc.AllocateSample()?;
        let buf = sample.GetBufferByIndex(0)?;
        let force_cpu = st.cfg.as_ref().is_some_and(|c| c.force_cpu);
        let own = sh.own;
        let dxgi = buf.cast::<IMFDXGIBuffer>().ok();
        if !t.first_logged {
            t.first_logged = true;
            // What this sample is, whichever path takes it: the evidence for why the GPU path runs or not.
            let detail = dxgi.as_ref().and_then(|dx| {
                let mut p = core::ptr::null_mut();
                dx.GetResource(&ID3D11Texture2D::IID, &mut p).ok()?;
                let tex = ID3D11Texture2D::from_raw(p);
                let mut dd = D3D11_TEXTURE2D_DESC::default();
                tex.GetDesc(&mut dd);
                let d = tex.GetDevice().ok()?;
                let prot = d.cast::<ID3D11Multithread>().map(|m| m.GetMultithreadProtected().as_bool()).ok();
                let sub = dx.GetSubresourceIndex().ok();
                // How Frame Server could share this texture with an app: an NT handle, a legacy handle, or neither.
                let res = |e: Error| format!("failed {:#010x}", e.code().0);
                let nt = match tex.cast::<IDXGIResource1>() {
                    Ok(r) => match r.CreateSharedHandle(None, DXGI_SHARED_RESOURCE_READ.0, PCWSTR::null()) {
                        Ok(h) => {
                            let _ = CloseHandle(h);
                            "ok".to_string()
                        }
                        Err(e) => res(e),
                    },
                    Err(e) => res(e),
                };
                let legacy = match tex.cast::<IDXGIResource>().and_then(|r| r.GetSharedHandle()) {
                    Ok(h) if !h.is_invalid() => "ok".to_string(), // a legacy handle is not owned: nothing to close
                    Ok(_) => "null handle".to_string(),
                    Err(e) => res(e),
                };
                Some(format!(
                    "; texture {}x{} format {} samples {} array {} subresource {sub:?} bind {:#x} misc {:#x}; its device: adapter {:?}, flags {:#x}, multithread-protected {prot:?}; sharing: CreateSharedHandle (NT) {nt}, GetSharedHandle (legacy) {legacy}",
                    dd.Width, dd.Height, dd.Format.0, dd.SampleDesc.Count, dd.ArraySize, dd.BindFlags, dd.MiscFlags, luid(&d), d.GetCreationFlags()
                ))
            });
            log(&format!(
                "first sample: DXGI buffer {}, D3D manager {}{}, force_cpu {force_cpu}{}",
                dxgi.is_some(),
                manager.is_some(),
                if own { " (ours: own allocator)" } else { "" },
                detail.unwrap_or_default()
            ));
        }
        let gpu = match dxgi.filter(|_| !force_cpu && !t.gpu_off) {
            Some(dx) => {
                let mut p = core::ptr::null_mut();
                dx.GetResource(&ID3D11Texture2D::IID, &mut p)?;
                let dst = ID3D11Texture2D::from_raw(p);
                let sub = dx.GetSubresourceIndex()?;
                // The manager's device when Frame Server gave one; otherwise the device that made the sample's texture
                // (Frame Server's allocator can hand out GPU samples without ever calling SetD3DManager on us).
                let (d, mt) = match &manager {
                    Some((m, h)) => {
                        let mut pd = core::ptr::null_mut();
                        // busy: a transient failure, retried next frame. A new device: reopen our handle for the next frame.
                        if let Err(er) = m.LockDevice(*h, &ID3D11Device::IID, &mut pd, false) {
                            if er.code() == MF_E_DXGI_NEW_VIDEO_DEVICE
                                && let Some((m, h)) = st.manager.as_mut()
                            {
                                let _ = m.CloseDeviceHandle(*h);
                                *h = m.OpenDeviceHandle()?;
                                t.mgr_tex = None;
                                log("D3D manager has a new device: handle reopened");
                            }
                            return Err(er);
                        }
                        (ID3D11Device::from_raw(pd), None)
                    }
                    None => {
                        let d = dst.GetDevice()?;
                        // Not our device: its immediate context may be in use on Frame Server's threads, so only use it
                        // if it is multithread-protected (Enter is a no-op otherwise).
                        let mt = d.cast::<ID3D11Multithread>().ok().filter(|m| m.GetMultithreadProtected().as_bool());
                        let Some(mt) = mt else {
                            log("sample's device is not multithread-protected: CPU copy for the rest of this stream (the request is retried with the next frame)");
                            t.gpu_off = true;
                            return Err(Error::new(E_UNEXPECTED, "sample device not multithread-protected"));
                        };
                        mt.Enter();
                        (d, Some(mt))
                    }
                };
                let r = (|| -> Result<()> {
                    if t.mgr_tex.as_ref().is_some_and(|(od, _)| od.as_raw() != d.as_raw()) && manager.is_none() {
                        // Samples from more than one device: reopening the ring every frame costs more than the CPU copy.
                        log("samples come from a second device: CPU copy for the rest of this stream (the request is retried with the next frame)");
                        t.gpu_off = true;
                        return Err(Error::new(E_UNEXPECTED, "sample device changed"));
                    }
                    if t.mgr_tex.as_ref().is_none_or(|(od, _)| od.as_raw() != d.as_raw()) {
                        // Once per stream and device: what we copy into, and whether both devices share the adapter.
                        let mut dd = D3D11_TEXTURE2D_DESC::default();
                        dst.GetDesc(&mut dd);
                        log(&format!(
                            "GPU path ({}): destination {}x{} format {} array {} bind {:#x} misc {:#x}; adapters: sample device {:?}, ours {:?}",
                            if own { "our own manager's device" } else if manager.is_some() { "manager device" } else { "sample's own device" },
                            dd.Width, dd.Height, dd.Format.0, dd.ArraySize, dd.BindFlags, dd.MiscFlags,
                            luid(&d), luid(&t._dev)
                        ));
                        if dd.Format != DXGI_FORMAT_NV12 || dd.Width < W || dd.Height < H || dd.SampleDesc.Count != 1 {
                            // CopySubresourceRegion would silently copy nothing: the app would get stale frames.
                            log("destination texture does not fit an NV12 1920x1080 copy: CPU copy for the rest of this stream (the request is retried with the next frame)");
                            t.gpu_off = true;
                            return Err(Error::new(E_UNEXPECTED, "destination texture does not fit"));
                        }
                        // Our own allocator's samples live on the ring's device: use the ring itself.
                        let ring = if d.as_raw() == t._dev.as_raw() {
                            t.tex.clone()
                        } else {
                            let d1: ID3D11Device1 = d.cast()?;
                            t.tex_handles.iter().map(|h| d1.OpenSharedResource1(*h)).collect::<Result<Vec<_>>>().inspect_err(|er| {
                                log(&format!("ring not opened on the sample's device ({er}): CPU copy for the rest of this stream (the request is retried with the next frame)"));
                                t.gpu_off = true;
                            })?
                        };
                        t.mgr_tex = Some((d.clone(), ring));
                    }
                    let src = &t.mgr_tex.as_ref().unwrap().1[slot].clone(); // owned: gpu_done below borrows t
                    // Inside ID3D11Multithread::Enter we block Frame Server's own use of its device: keep those waits short.
                    let wait = if manager.is_some() { 100 } else { 8 };
                    let km: IDXGIKeyedMutex = src.cast()?;
                    if !crate::keyed_acquire(&km, 0, wait)? {
                        return Err(Error::new(ERROR_TIMEOUT.to_hresult(), "ring slot busy"));
                    }
                    // From here every exit releases the ring slot (AcquireSync is not recursive: a leaked slot stalls).
                    let copied = (|| -> Result<()> {
                        // If the allocator's texture is itself keyed-mutex shared, hold it too while writing.
                        let dkm = dst.cast::<IDXGIKeyedMutex>().ok();
                        if let Some(k) = &dkm
                            && !crate::keyed_acquire(k, 0, wait)?
                        {
                            // A fresh sample should be free: Frame Server's key protocol must differ. Don't wait on it again.
                            log("allocator texture's keyed mutex not free: CPU copy for the rest of this stream (the request is retried with the next frame)");
                            t.gpu_off = true;
                            return Err(Error::new(ERROR_TIMEOUT.to_hresult(), "allocator texture busy"));
                        }
                        let c = d.GetImmediateContext();
                        if let Ok(c) = &c {
                            c.CopySubresourceRegion(&dst, sub, 0, 0, 0, src, 0, None);
                            c.Flush();
                            if own {
                                // Nothing makes Frame Server's reads wait for our copy (it likely ignores the keyed
                                // mutex too): wait (bounded) for the GPU to finish it before the sample goes out.
                                gpu_done(t, &d);
                            }
                        }
                        if let Some(k) = &dkm {
                            let _ = k.ReleaseSync(0);
                        }
                        c.map(|_| ())
                    })();
                    let released = km.ReleaseSync(0);
                    copied.and(released)
                })();
                match (&manager, &mt) {
                    (Some((m, h)), _) => {
                        let _ = m.UnlockDevice(*h, false);
                    }
                    (None, Some(mt)) => mt.Leave(),
                    _ => {}
                }
                r?;
                true
            }
            None => {
                let km: IDXGIKeyedMutex = t.tex[slot].cast()?;
                if !crate::keyed_acquire(&km, 0, 100)? {
                    return Err(Error::new(ERROR_TIMEOUT.to_hresult(), "ring slot busy"));
                }
                t.ctx.CopyResource(&t.staging, &t.tex[slot]);
                km.ReleaseSync(0)?;
                let mut m = D3D11_MAPPED_SUBRESOURCE::default();
                t.ctx.Map(&t.staging, 0, D3D11_MAP_READ, 0, Some(&mut m))?;
                let src = m.pData as *const u8;
                let sp = m.RowPitch as usize;
                let r = (|| -> Result<()> {
                    let (dst, dp, b2) = match buf.cast::<IMF2DBuffer>() {
                        Ok(b) => {
                            let (mut p, mut pitch) = (core::ptr::null_mut(), 0i32);
                            b.Lock2D(&mut p, &mut pitch)?;
                            if pitch < W as i32 {
                                let _ = b.Unlock2D();
                                return Err(Error::new(E_UNEXPECTED, format!("buffer pitch {pitch} (bottom-up or short)")));
                            }
                            (p, pitch as usize, Some(b))
                        }
                        Err(_) => {
                            let mut p = core::ptr::null_mut();
                            buf.Lock(&mut p, None, None)?;
                            (p, W as usize, None)
                        }
                    };
                    for row in 0..(H as usize * 3 / 2) {
                        core::ptr::copy_nonoverlapping(src.add(row * sp), dst.add(row * dp), W as usize);
                    }
                    match b2 {
                        Some(b) => b.Unlock2D()?,
                        None => {
                            buf.Unlock()?;
                            buf.SetCurrentLength(W * H * 3 / 2)?;
                        }
                    }
                    Ok(())
                })();
                t.ctx.Unmap(&t.staging, 0);
                r?;
                false
            }
        };
        sample.SetSampleTime(time)?;
        sample.SetSampleDuration(FRAME_100NS)?;
        if let Some(tok) = &token {
            sample.SetUnknown(&MFSampleExtension_Token, tok)?;
        }
        sh.queue.QueueEventParamUnk(MEMediaSample.0 as u32, &GUID::zeroed(), S_OK, &sample)?;
        if t.sent_lat.len() < 1_000_000 {
            t.sent_lat.push(MFGetSystemTime() - time);
        }
        let h = t.hdr();
        h.read_count.fetch_add(1, Ordering::Release);
        h.last_read_time.store(time, Ordering::Release);
        if gpu { &h.gpu_samples } else { &h.cpu_samples }.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl IMFMediaEventGenerator_Impl for MediaStream_Impl {
    fn GetEvent(&self, flags: MEDIA_EVENT_GENERATOR_GET_EVENT_FLAGS) -> Result<IMFMediaEvent> {
        unsafe { self.sh.queue.GetEvent(flags.0) }
    }
    fn BeginGetEvent(&self, cb: Ref<IMFAsyncCallback>, state: Ref<IUnknown>) -> Result<()> {
        unsafe { self.sh.queue.BeginGetEvent(cb.as_ref(), state.as_ref()) }
    }
    fn EndGetEvent(&self, r: Ref<IMFAsyncResult>) -> Result<IMFMediaEvent> {
        unsafe { self.sh.queue.EndGetEvent(r.as_ref()) }
    }
    fn QueueEvent(&self, met: u32, ext: *const GUID, hr: HRESULT, v: *const PROPVARIANT) -> Result<()> {
        unsafe { self.sh.queue.QueueEventParamVar(met, ext, hr, v) }
    }
}

impl IMFMediaStream_Impl for MediaStream_Impl {
    fn GetMediaSource(&self) -> Result<IMFMediaSource> {
        self.source.lock().unwrap().clone().ok_or_else(|| MF_E_SHUTDOWN.into())
    }
    fn GetStreamDescriptor(&self) -> Result<IMFStreamDescriptor> {
        Ok(self.descriptor.clone())
    }
    fn RequestSample(&self, token: Ref<IUnknown>) -> Result<()> {
        if self.sh.shut.load(Ordering::SeqCst) {
            return Err(MF_E_SHUTDOWN.into());
        }
        let mut st = self.sh.st.lock().unwrap();
        if !st.running {
            return Err(MF_E_MEDIA_SOURCE_WRONGSTATE.into());
        }
        st.requests += 1;
        st.pending.push_back(token.as_ref().cloned());
        deliver_pending(&self.sh, &mut st);
        Ok(())
    }
}

impl IMFMediaStream2_Impl for MediaStream_Impl {
    fn SetStreamState(&self, v: MF_STREAM_STATE) -> Result<()> {
        log(&format!("SetStreamState {}", v.0));
        match v {
            MF_STREAM_STATE_STOPPED => self.stop(),
            MF_STREAM_STATE_PAUSED => {
                let mut st = self.sh.st.lock().unwrap();
                if !st.running {
                    return Err(MF_E_INVALID_STATE_TRANSITION.into());
                }
                st.paused = true;
                Ok(())
            }
            MF_STREAM_STATE_RUNNING => {
                {
                    let mut st = self.sh.st.lock().unwrap();
                    if st.running && st.paused {
                        st.paused = false;
                        // The engine may have closed the ring while no frames were read: tell it to open it again.
                        if let Some(t) = &st.transport {
                            unsafe {
                                let _ = SetEvent(t.start_evt);
                            }
                        }
                        deliver_pending(&self.sh, &mut st);
                        return Ok(());
                    }
                }
                let ty = unsafe { self.descriptor.GetMediaTypeHandler()?.GetCurrentMediaType()? };
                self.start(&ty)
            }
            _ => Err(MF_E_INVALID_STATE_TRANSITION.into()),
        }
    }
    fn GetStreamState(&self) -> Result<MF_STREAM_STATE> {
        let st = self.sh.st.lock().unwrap();
        Ok(match (st.running, st.paused) {
            (false, _) => MF_STREAM_STATE_STOPPED,
            (true, true) => MF_STREAM_STATE_PAUSED,
            (true, false) => MF_STREAM_STATE_RUNNING,
        })
    }
}

impl IKsControl_Impl for MediaStream_Impl {
    fn KsProperty(&self, _: *const KSIDENTIFIER, _: u32, _: *mut c_void, _: u32, _: *mut u32) -> Result<()> {
        Err(not_found())
    }
    fn KsMethod(&self, _: *const KSIDENTIFIER, _: u32, _: *mut c_void, _: u32, _: *mut u32) -> Result<()> {
        Err(not_found())
    }
    fn KsEvent(&self, _: *const KSIDENTIFIER, _: u32, _: *mut c_void, _: u32, _: *mut u32) -> Result<()> {
        Err(not_found())
    }
}
