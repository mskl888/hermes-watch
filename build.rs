fn main() {
    // sherpa-onnx 离线 ASR：o .so 都在 jni-lib/armeabi-v7a/（libsherpa_wrap + sherpa-onnx-c-api + onnxruntime）
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/jni-lib/armeabi-v7a");
    println!("cargo:rustc-link-search=native={}", dir);
    println!("cargo:rustc-link-lib=dylib=sherpa_wrap");
    // 传递依赖也在同目录，让链接器能解析
    println!("cargo:rustc-link-lib=dylib=sherpa-onnx-c-api");
    println!("cargo:rustc-link-lib=dylib=onnxruntime");
    println!("cargo:rerun-if-changed=jni/sherpa_wrap.c");
}