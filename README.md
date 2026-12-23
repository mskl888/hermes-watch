# hermes-watch

手表上的语音助手：**本地离线听写 + 本地离线朗读 + 云端文字对话**。

华为 Watch 3 Pro（HarmonyOS / Android 10，armeabi-v7a）实测流畅；4 核 A53 低算力下双离线引擎（ASR + TTS）全部本地运行，只有文字对话走云端。

无 Java / 无 DEX，纯 `NativeActivity` + Rust 实现，32 位 `armeabi-v7a`。

## 架构

| 环节 | 方案 | 联网 |
|---|---|---|
| 听写（语音→文字） | sherpa-onnx + 阿里 SenseVoice-Small（int8） | 离线 |
| 朗读（文字→语音） | sherpa-onnx + VITS piper 小雅音色 | 离线 |
| 对话（文字→文字） | 火山方舟 chat/completions | 云端，按 token 计费 |

## 功能

- 按一下手表下键开始对讲，再按停止
- 气泡式聊天 UI（用户 / AI 两种气泡上下交替），自绘圆屏界面
- 会话记忆持久化，可向上翻看历史（滑动翻页，有「↑ n/总数」位置指示）
- 状态点右下角（绿=在线，红=在听，蓝=思考回答，灰=离线）
- 录音排队不中断：单 worker 串行队列，连续说话每 8 秒强制断一句，AI 排队回答
- 微信式语音点播：每条录音存成 WAV，点气泡可回放 / 本地离线重读
- 聊天记录导出 Markdown
- 上下文滚动压缩、WAKE_LOCK 防后台杀、idle 超时自动退出省电

## 目录

```
src/lib.rs        # 主逻辑：录音线程(VAD) + 单 worker 串行队列 + 点播播放线程 + 自绘 UI
jni/sherpa_wrap.c # sherpa-onnx 极简 C 包装层（new/transcribe/free_text/tts_new/tts_generate/free_samples）
jni/c-api.h       # sherpa-onnx 公开 C 头文件（Apache-2.0，版权归 Xiaomi）
build.rs          # 链接 jni-lib 下三个 .so
build_apk.sh      # NDK 交叉编译 + cargo ndk + 打包签名
install.sh        # adb 连接手表后安装
```

## 构建

### 1. 下载 sherpa-onnx Android 预编译库（不入本仓库）

从 [sherpa-onnx GitHub Releases](https://github.com/k2-fsa/sherpa-onnx/releases) 下载 Android 版，
取出下面两个 .so 放到 `jni-lib/armeabi-v7a/`：

- `libonnxruntime.so`
- `libsherpa-onnx-c-api.so`

`libsherpa_wrap.so` 无需手编，`build_apk.sh` 会用 NDK 从 `jni/sherpa_wrap.c` 自动编译。

### 2. 设置 key 并打包

```bash
WATCH_ARK_KEY=ark-xxx ./build_apk.sh
./install.sh   # adb 连接手表后安装
```

key 通过 `env!` 编译期注入，源码中不含任何明文密钥；产物（`target/`、`*.apk`）已被 `.gitignore` 排除。

### 3. 模型放到手表

```
/sdcard/Android/data/com.hermes.watch/files/asr/   # model.int8.onnx + tokens.txt（SenseVoice）
/sdcard/Android/data/com.hermes.watch/files/tts/   # 小雅 onnx + 配套文件（VITS piper）
```

## 技术栈

- `android-activity` 0.6.2（NativeActivity）
- `cargo-ndk` 交叉编译（armeabi-v7a）
- `jni` + `ndk` 调用 `AudioRecord` / `AudioTrack`
- sherpa-onnx（离线 ASR/TTS）+ onnxruntime
- `ureq` 走火山方舟 chat API，`serde_json` 序列化
- `ab_glyph` 文字渲染，子集化中文字体（`fonts/ui.ttf`）

## 第三方组件与授权

| 组件 | 用途 | 许可证 / 版权 |
|---|---|---|
| sherpa-onnx（含 `jni/c-api.h`） | ASR/TTS 推理引擎 | Apache-2.0（© Xiaomi Corporation） |
| onnxruntime | 推理后端 | MIT |
| SenseVoice-Small | 离线识别模型 | Apache-2.0（阿里巴巴） |
| piper `zh_CN-xiao_ya-medium` | 离线朗读音色 | 基于标贝 BZNSYP 语料训练，模型权重**未包含在本仓库**；商用前请自行确认标贝数据授权 |
| 文泉驿微米黑（`fonts/ui.ttf` 子集化） | 中文字体 | Apache-2.0 |

本仓库只含源码、接口头文件与字体子集，**不包含模型权重与第三方预编译二进制**。再分发需保留上述组件的版权声明与许可证文本。

## 待办 / 已知限制

- 蓝牙走手机网络兜底：系统受限，已放弃
- 装/删程序、跨 App 操控：需 root 或无障碍服务，本表无，未做

## License

- 本项目源码：MIT（见 [LICENSE](LICENSE)）。
- 第三方组件遵循各自许可证（见上表）。