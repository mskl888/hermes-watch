#!/bin/bash
# 安装到华为手表（绕过「未知来源安装」拦截：冻结安装器→安装→解冻）
# 用法: ./install.sh [apk路径]  默认 hermes_watch-signed.apk
set -e
cd "$(dirname "$0")"
APK="${1:-hermes_watch-signed.apk}"
ADB=/usr/lib/android-sdk/platform-tools/adb

"$ADB" connect 192.168.3.173:5555 >/dev/null 2>&1 || true

# 冻结安装器以绕过华为手表拦截
"$ADB" shell pm disable-user --user 0 com.android.packageinstaller >/dev/null 2>&1 || true

# 安装（无论成败都要解冻）
"$ADB" install -r "$APK" || true
INSTALL_EXIT=$?

# 立刻解冻，否则系统安装界面失效
"$ADB" shell pm enable --user 0 com.android.packageinstaller >/dev/null 2>&1 || true

if [ $INSTALL_EXIT -eq 0 ]; then
  echo "安装成功"
else
  echo "安装失败 (exit=$INSTALL_EXIT)"
fi