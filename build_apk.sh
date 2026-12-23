#!/bin/bash
# 编译 + 打包 + 签名 Hermes 手表 APK（armeabi-v7a / API 29）
# 用法: WATCH_ARK_KEY=你的火山key ./build_apk.sh
set -e
cd "$(dirname "$0")"

if [ -z "$WATCH_ARK_KEY" ]; then
  echo "错误：请先设置 WATCH_ARK_KEY 环境变量（火山方舟 key，chat/ASR/TTS 全用）" >&2
  echo "用法: WATCH_ARK_KEY=ark-xxx ./build_apk.sh" >&2
  exit 1
fi

NDK_HOME="$HOME/.local/android/android-ndk-r27b"
BT="$HOME/.local/android/android-14"
AJAR="$HOME/.local/android/platforms/android-10/android.jar"
JAVA="$HOME/.local/android/jre/jdk-17.0.21.1+2-jre/bin/java"
KEYTOOL="$HOME/.local/android/jre/jdk-17.0.21.1+2-jre/bin/keytool"
ABI=armeabi-v7a

# 1. 交叉编译 sherpa-onnx C 包装层（本地离线 ASR，jni/sherpa_wrap.c）
CLANG="$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/armv7a-linux-androideabi29-clang"
mkdir -p "jni-lib/$ABI"
"$CLANG" -shared -fPIC -O2 -std=c11 -I jni -o "jni-lib/$ABI/libsherpa_wrap.so" \
  jni/sherpa_wrap.c -L"jni-lib/$ABI" -lsherpa-onnx-c-api

# 2. 交叉编译 .so
source "$HOME/.cargo/env"
export ANDROID_NDK_HOME="$NDK_HOME"
cargo ndk -P 29 -t "$ABI" -o target/android build --release

# 3. 组装 APK 目录
rm -rf stage && mkdir -p "stage/lib/$ABI"
cp "target/android/$ABI/libhermes_watch.so" "stage/lib/$ABI/"
cp "jni-lib/$ABI/libsherpa_wrap.so" "jni-lib/$ABI/libsherpa-onnx-c-api.so" "jni-lib/$ABI/libonnxruntime.so" "stage/lib/$ABI/"

# 3. aapt2 链接 manifest
"$BT/aapt2" link -o stage/app.apk -I "$AJAR" --manifest AndroidManifest.xml

# 4. 塞入 .so
(cd stage && zip -q app.apk "lib/$ABI/"*.so)

# 5. zipalign
"$BT/zipalign" -f 4 stage/app.apk stage/aligned.apk

# 6. 签名（debug keystore）
[ -f debug.keystore ] || "$KEYTOOL" -genkeypair -v \
  -keystore debug.keystore -alias androiddebugkey -keyalg RSA -keysize 2048 \
  -validity 10000 -storepass android -keypass android \
  -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
"$JAVA" -jar "$BT/lib/apksigner.jar" sign \
  --ks debug.keystore --ks-pass pass:android --key-pass pass:android \
  --out hermes_watch-signed.apk stage/aligned.apk

"$JAVA" -jar "$BT/lib/apksigner.jar" verify hermes_watch-signed.apk >/dev/null 2>&1
echo "OK: $(pwd)/hermes_watch-signed.apk ($(du -h hermes_watch-signed.apk | cut -f1))"