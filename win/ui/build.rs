// The logo (assets/despudder.ico, from docs/logo.png) as deSpudder.exe's icon resource.
fn main() {
    println!("cargo:rerun-if-changed=assets/despudder.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let mut r = winresource::WindowsResource::new();
    r.set_icon("assets/despudder.ico").set("FileDescription", "deSpudder").set("ProductName", "deSpudder");
    if let Err(e) = r.compile() {
        // the MSVC build (CI) must carry the icon; a cross-check without a resource compiler may skip it
        if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            panic!("icon resource: {e}");
        }
        println!("cargo:warning=icon resource skipped: {e}");
    }
}
