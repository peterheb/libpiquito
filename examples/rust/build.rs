use std::path::PathBuf;
use std::process::Command;

// libpiquito.a, from the top of the tree (`make libpiquito.a`) or PIQUITO_LIB_DIR,
// and what it needs of its own: libm and pthreads, and with an NPU what
// build.opts, which make writes beside it, says it was built with: Core ML
// and Foundation for ANE=1, Metal and Foundation for METAL=1 (a Mac's
// default), libdl for QNN=1 off Windows. The archive is linked from
// a copy in OUT_DIR, where nothing else is: given -lpiquito, macOS's linker
// takes libpiquito.dylib over libpiquito.a beside it, and `make shared` leaves
// one there.
fn main() {
    let dir = std::env::var("PIQUITO_LIB_DIR")
        .unwrap_or_else(|_| format!("{}/../..", env!("CARGO_MANIFEST_DIR")));
    let out = std::env::var("OUT_DIR").unwrap();
    std::fs::copy(format!("{dir}/libpiquito.a"), format!("{out}/libpiquito.a")).unwrap_or_else(
        |e| panic!("{dir}/libpiquito.a: {e} (make libpiquito.a at the top of the tree)"),
    );
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=piquito");
    // Windows with MSYS2's toolchain links winpthreads into the binary, as
    // the Makefile does ./piquito-c, so it runs outside MSYS2's shell; the
    // unwinder too, by .cargo/config.toml's crt-static
    let windows_gnu = std::env::var("CARGO_CFG_WINDOWS").is_ok()
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    println!("cargo:rustc-link-lib=m");
    println!(
        "cargo:rustc-link-lib={}pthread",
        if windows_gnu { "static=" } else { "" }
    );
    let opts = std::fs::read_to_string(format!("{dir}/build.opts")).unwrap_or_default();
    let with = |o| opts.split_whitespace().any(|x| x == o);
    if with("ANE=1") {
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
    if with("METAL=1") {
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
    if (with("QNN=1") || with("VULKAN=1"))
        && std::env::var("CARGO_CFG_WINDOWS").is_err()
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
    {
        println!("cargo:rustc-link-lib=dl");
    }
    // the neon-sme backend's SME routines (__arm_tpidr2_save among them),
    // which clang links into a program of its own and rustc's link leaves
    // out, are in libclang_rt.osx.a, in the runtime folder of the clang
    // that compiled the archive, as piquito-server's build.rs finds it
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
    {
        link_clang_runtime();
    }
    println!("cargo:rerun-if-changed={dir}/libpiquito.a");
    println!("cargo:rerun-if-changed={dir}/build.opts");
    println!("cargo:rerun-if-env-changed=PIQUITO_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CC");
}

/// libclang_rt.osx.a from the runtime folder of $CC, or of cc, the compiler
/// the Makefile takes where CC is not set
fn link_clang_runtime() {
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let dir = Command::new(&cc)
        .arg("--print-runtime-dir")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| PathBuf::from(s.trim()))
        .filter(|d| d.join("libclang_rt.osx.a").is_file());
    match dir {
        Some(d) => {
            println!("cargo:rustc-link-search=native={}", d.display());
            println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
        }
        None => println!(
            "cargo:warning=no libclang_rt.osx.a in {cc}'s runtime folder: the neon-sme backend will not link"
        ),
    }
}
