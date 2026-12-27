use std::path::PathBuf;
use std::process::Command;

#[test]
fn upstream_rtm_catch2_and_pure_c11_suite() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ws_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let runner = ws_root.join("c_rtm_tests/run_c_tests.sh");
    assert!(runner.exists(), "Missing C test runner at {runner:?}");

    let output = Command::new("bash")
        .arg(&runner)
        .current_dir(ws_root)
        .output()
        .expect("Failed to invoke c_rtm_tests/run_c_tests.sh");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "Upstream RTM Catch2 / Pure C11 FFI suite failed!\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    );
    assert!(
        stdout.contains("[Pure C11 ABI] All mulga_ffi.h C11 assertions passed!"),
        "Missing pure C11 pass marker in stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("All tests passed (4211 assertions in 37 test cases)"),
        "Unexpected Catch2 summary in stdout:\n{stdout}"
    );
}
