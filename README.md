# hermes-watch

华为手表（Watch 3 Pro / Android 10）上的纯 Rust 语音对讲 Agent。

无 Java / 无 DEX，纯 `NativeActivity` + Rust 实现，32 位 `armeabi-v7a`。

## 功能

- 按一下手表下键开始对讲，再按停止
- 气泡式聊天 UI（用户 / AI 两种气泡上下交替）
- 会话记忆持久化，可向上翻看历史
- 状态点右下角（绿=在线，红=在听，蓝=思考回答，灰=离线）
- 录音排队不中断，单进程防多重声音
- 我们 / 微信式语音点播：每条录音存成 WAV，点气泡可回放，下边是转写文字
- 聊天记录导出 Markdown
- 上下文滚动压缩、WAKE_LOCK 防后台杀

## 构建

```bash
# 首次需先安装 cargo-ndk 和 NDK，见脚本内注释
WATCH_ARK_KEY=你的火山方舟key ./build_apk.sh
./install.sh   # adb 连接手表后安装
```

> **安全说明**：API key 通过编译期环境变量 `WATCH_ARK_KEY` 注入（`env!("WATCH_ARK_KEY")`），
> 不写入任何源码或文件。请勿把含 key 的编译产物（`target/`、`*.apk`）提交到仓库，
> 已有 `.gitignore` 守护。

## 技术栈

- `android-activity` 0.6.2（NativeActivity）
- `cargo-ndk` 交叉编译（armeabi-v7a）
- `jni` + `ndk` 调用 `AudioRecord` / `AudioTrack` / `MediaPlayer`
- `ureq` 走火山方舟 API（chat/ASR/TTS 全走 Ark），`serde_json` 序列化
- `ab_glyph` 文字渲染，子集化中文字体（`fonts/ui.ttf`，源自文泉驿微米黑，Apache-2.0）

## 待办 / 已知限制

- 蓝牙走手机网络兜底：系统受限，已放弃
- 装/删程序、跨 App 操控：需 root 或无障碍服务，本表无，未做