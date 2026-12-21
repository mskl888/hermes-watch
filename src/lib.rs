//! Hermes 手表语音对讲客户端 —— 连续对讲 + 聊天记忆
//! 链路：持续录音 + VAD 静音断句 → 排队 → DeepSeek ASR → chat（带历史上下文）→ TTS → 蓝牙耳机播报
//! 界面：圆屏气泡聊天（用户/ AI 两色交替）+ 右下角状态点 + 可上下翻页
//! 全程纯 Rust + JNI（AudioRecord / AudioTrack / AudioManager SCO / ab_glyph）。
//! 单进程单 worker：录音输入不中断、句子排队串行处理，保证永远只有一个声音。

use ab_glyph::{point, Font, FontVec, PxScale, ScaleFont};
use android_activity::input::{InputEvent, KeyAction, Keycode, MotionAction, MotionEvent};
use android_activity::ndk::hardware_buffer_format::HardwareBufferFormat;
use android_activity::ndk::native_window::NativeWindow;
use android_activity::{AndroidApp, InputStatus, MainEvent, PollEvent};
use jni::objects::{JObject, JValue};
use jni::sys::jobject;
use jni::{jni_sig, jni_str, JavaVM};
use std::cell::Cell;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ============ 配置 ============
const API_KEY: &str = env!("WATCH_API_KEY"); // 编译期注入，勿写入源码或日志
const ASR_URL: &str = "https://api.deepseek.com/v1/tools/asr";
const TTS_URL: &str = "https://api.deepseek.com/v1/tools/tts";
const CHAT_URL: &str = "https://api.deepseek.com/chat/completions";
const MODEL: &str = "deepseek-flash";
const VOICE_ID: &str = "stella";
const RATE_REC: i32 = 16000; // 录音采样率
const RATE_PLAY: i32 = 24000; // TTS PCM 采样率

const SYSTEM_PROMPT: &str = "你是手表上的语音助手。回答必须非常简短、直接、口语化，直奔要害，一句话说清。不要铺垫、不要客套、不要寒暄。可以结合聊天历史理解上下文，但不要复述历史。";

// VAD / 断句参数
const VAD_THRESHOLD: f32 = 400.0; // RMS 阈值（PCM16）
const SILENCE_MS: u128 = 650; // 静音多久判定一句话结束
const MIN_SENTENCE_MS: u128 = 900; // 最短有效句长
const MAX_SENTENCE_MS: u128 = 20_000; // 最长句长（超长强制断句）

const FONT_DATA: &[u8] = include_bytes!("../fonts/ui.ttf");

// 状态机
const ST_OFF: u8 = 0; // 待机（未启动对讲）
const ST_LISTEN: u8 = 1;
const ST_THINK: u8 = 2;
const ST_SPEAK: u8 = 3;
const ST_ERROR: u8 = 4;

// 历史条数上限（内存 + 文件都不无限增长）
const HISTORY_MAX: usize = 400;
// 上下文窗口：chat 时带上最近多少条（滚动压缩，防上下文爆炸）
const CONTEXT_MAX: usize = 6;
// 一屏最多显示的气泡条数
const MAX_BUBBLES: usize = 2;

#[derive(Debug)]
struct AppErr(String);
impl std::fmt::Display for AppErr {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for AppErr {}
impl From<jni::errors::Error> for AppErr {
    fn from(e: jni::errors::Error) -> Self {
        AppErr(format!("jni: {}", e))
    }
}
impl From<String> for AppErr {
    fn from(e: String) -> Self {
        AppErr(e)
    }
}
impl From<&str> for AppErr {
    fn from(e: &str) -> Self {
        AppErr(e.to_string())
    }
}

// 一条聊天记录：role 0=用户 1=AI 2=系统提示
#[derive(Clone)]
struct Msg {
    role: u8,
    text: String,
    audio: Option<String>, // 用户语音消息的录音文件名（可点播）
}

// 气泡点击命中区（渲染时记录，用于点击语音气泡点播）
#[derive(Clone)]
struct BubbleHit {
    idx: usize, // history 中的绝对索引
    y0: f32,
    y1: f32,
    has_voice: bool,
}

struct Shared {
    state: AtomicU8,
    enabled: AtomicBool,      // 对讲模式是否开启（下键切换）
    gen: AtomicU64,           // 对讲代际（每次切换 +1，作废旧录音，避免串台）
    sentence: Mutex<Vec<u8>>, // 当前句子 PCM16 mono
    interrupt: AtomicBool,    // 播报被触摸/下键打断
    history: Mutex<Vec<Msg>>, // 聊天记忆
    scroll: Mutex<usize>,     // 翻页偏移：0=最新，越大越早
    notice: Mutex<String>,    // 临时提示（错误等）
    screen_h: AtomicU32,      // 屏幕高度（用于翻页上下半屏判定）
    hist_path: String,                // 历史持久化路径
    activity: usize,                  // Activity 指针
    voice_req: Mutex<Option<String>>, // 点播请求：录音文件名
    hits: Mutex<Vec<BubbleHit>>,      // 当前屏气泡命中区
    play_lock: Mutex<()>,             // 全局播放互斥，保证单声音
}

impl Shared {
    fn new(activity: usize, hist_path: String) -> Self {
        let history = load_history(&hist_path);
        Self {
            state: AtomicU8::new(ST_OFF),
            enabled: AtomicBool::new(false),
            gen: AtomicU64::new(0),
            sentence: Mutex::new(Vec::new()),
            interrupt: AtomicBool::new(false),
            history: Mutex::new(history),
            scroll: Mutex::new(0),
            notice: Mutex::new(String::new()),
            screen_h: AtomicU32::new(466),
            hist_path,
            activity,
            voice_req: Mutex::new(None),
            hits: Mutex::new(Vec::new()),
            play_lock: Mutex::new(()),
        }
    }
    fn state(&self) -> u8 {
        self.state.load(Ordering::SeqCst)
    }
    fn set_state(&self, s: u8) {
        self.state.store(s, Ordering::SeqCst);
    }
    fn enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }
    fn set_enabled(&self, v: bool) {
        self.enabled.store(v, Ordering::SeqCst);
    }
    fn gen(&self) -> u64 {
        self.gen.load(Ordering::SeqCst)
    }
    fn bump_gen(&self) {
        self.gen.fetch_add(1, Ordering::SeqCst);
    }
    // 追加一条历史并持久化；新消息到来时翻页回最新
    fn push_history(&self, role: u8, text: &str, audio: Option<String>) {
        {
            let mut h = self.history.lock().unwrap();
            h.push(Msg {
                role,
                text: text.trim().to_string(),
                audio,
            });
            if h.len() > HISTORY_MAX {
                let drop = h.len() - HISTORY_MAX;
                h.drain(0..drop);
            }
        }
        *self.scroll.lock().unwrap() = 0;
        self.save_history();
    }
    fn save_history(&self) {
        if self.hist_path.is_empty() {
            return;
        }
        let h = self.history.lock().unwrap();
        let arr: Vec<serde_json::Value> = h
            .iter()
            .map(|m| {
                let mut j = serde_json::json!({"r": m.role, "t": m.text});
                if let Some(a) = &m.audio {
                    j["a"] = serde_json::json!(a);
                }
                j
            })
            .collect();
        if let Ok(s) = serde_json::to_string(&arr) {
            let _ = std::fs::write(&self.hist_path, &s);
            // 顺手导出一份 Markdown（需求11，可从手机/后台查看）
            let md_path = self.hist_path.replace("history.json", "hermes_history.md");
            let mut md = String::from("# Hermes 手表聊天记录\n\n");
            for m in h.iter() {
                let who = match m.role {
                    0 => "我",
                    1 => "AI",
                    _ => "系统",
                };
                let mut line = format!("**{}**: {}", who, m.text);
                if let Some(a) = &m.audio {
                    line.push_str(&format!("  _(语音: {})_", a));
                }
                md.push_str(&format!("{}\n\n", line));
            }
            let _ = std::fs::write(&md_path, md);
        }
    }
}

fn load_history(path: &str) -> Vec<Msg> {
    if path.is_empty() {
        return Vec::new();
    }
    let data = match std::fs::read_to_string(path) {
        Ok(d) => d,
        Err(_) => return Vec::new(),
    };
    let v: serde_json::Value = match serde_json::from_str(&data) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    if let Some(arr) = v.as_array() {
        for it in arr {
            if let (Some(r), Some(t)) = (it["r"].as_u64(), it["t"].as_str()) {
                out.push(Msg {
                    role: r as u8,
                    text: t.to_string(),
                    audio: it["a"].as_str().map(|s| s.to_string()),
                });
            }
        }
    }
    out
}

// ============ 字体（懒初始化）============
fn font() -> &'static FontVec {
    static F: OnceLock<FontVec> = OnceLock::new();
    F.get_or_init(|| FontVec::try_from_vec_and_index(FONT_DATA.to_vec(), 0).expect("parse ui.ttf"))
}

// ============ 程序入口 ============
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("hermes_watch"),
    );
    // 单实例防护：一个进程内主循环只允许跑一次，防止多重录音/多重声音（需求9/10）
    static RUNNING: AtomicBool = AtomicBool::new(false);
    if RUNNING.swap(true, Ordering::SeqCst) {
        log::warn!("android_main re-entered, skip duplicate instance");
        return;
    }
    log::info!("android_main start (continuous mode)");

    let _vm = unsafe { JavaVM::from_raw(app.vm_as_ptr() as *mut jni::sys::JavaVM) };

    // 持久化路径：应用专属外部目录（无权限要求，adb pull 可取）
    let hist_path = app
        .external_data_path()
        .or_else(|| app.internal_data_path())
        .map(|p| p.join("history.json").to_string_lossy().to_string())
        .unwrap_or_default();
    log::info!("hist_path: {}", hist_path);

    let shared = Arc::new(Shared::new(app.activity_as_ptr() as usize, hist_path));

    // 单 worker 串行队列（需求8/9/10：录音排队、只一个声音）
    let (tx, rx) = mpsc::channel::<(u64, Vec<u8>)>();
    spawn_record(shared.clone(), tx);
    spawn_worker(shared.clone(), rx);
    spawn_voice_player(shared.clone());

    let running = Cell::new(true);
    let perms_done = Cell::new(false);

    loop {
        app.poll_events(Some(Duration::from_millis(33)), |event| {
            if let PollEvent::Main(m) = event {
                match m {
                    MainEvent::InitWindow { .. } => {
                        if !perms_done.get() {
                            perms_done.set(true);
                            if let Some(w) = app.native_window() {
                                let _ = w.set_buffers_geometry(
                                    0,
                                    0,
                                    Some(HardwareBufferFormat::R8G8B8A8_UNORM),
                                );
                            }
                            request_setup(&app);
                        }
                    }
                    MainEvent::InputAvailable => handle_input(&app, &shared),
                    MainEvent::Destroy => running.set(false),
                    _ => {}
                }
            }
        });

        if !running.get() {
            break;
        }
        if let Some(w) = app.native_window() {
            render(&w, &shared);
        }
    }
    log::info!("android_main exit");
}

// ============ 输入：按键 = 启动/停止；触摸 = 打断 / 翻页 ============
fn handle_input(app: &AndroidApp, shared: &Arc<Shared>) {
    let mut iter = match app.input_events_iter() {
        Ok(i) => i,
        Err(_) => return,
    };
    iter.next(|event| match event {
        InputEvent::KeyEvent(k) => {
            // 只响应「按下」且非重复长按
            if k.action() == KeyAction::Down && k.repeat_count() == 0 {
                let code = k.key_code();
                log::info!("KEY down: {:?}", code);
                if !is_system_key(code) {
                    toggle_talk(shared);
                }
            }
            InputStatus::Handled
        }
        InputEvent::MotionEvent(motion) => {
            if let MotionAction::Down = motion.action() {
                handle_touch(shared, &motion);
            }
            InputStatus::Handled
        }
        _ => InputStatus::Unhandled,
    });
}

// 排除电源/主页/返回/音量等系统键，其余物理键（如下键）都触发切换
fn is_system_key(c: Keycode) -> bool {
    matches!(
        c,
        Keycode::Home
            | Keycode::Back
            | Keycode::Power
            | Keycode::VolumeUp
            | Keycode::VolumeDown
            | Keycode::Menu
    )
}

fn toggle_talk(shared: &Arc<Shared>) {
    if shared.enabled() {
        // 停止：打断播报，作废旧录音，清残句，回到待机
        shared.set_enabled(false);
        shared.bump_gen();
        shared.interrupt.store(true, Ordering::SeqCst);
        shared.sentence.lock().unwrap().clear();
        shared.set_state(ST_OFF);
        log::info!("toggle: 停止对讲");
    } else {
        shared.set_enabled(true);
        shared.bump_gen();
        shared.set_state(ST_LISTEN);
        log::info!("toggle: 启动对讲");
    }
}

fn handle_touch(shared: &Arc<Shared>, motion: &MotionEvent) {
    let y = motion.pointer_at_index(0).y();
    // 播报中点击 = 立即打断
    if shared.state() == ST_SPEAK {
        shared.interrupt.store(true, Ordering::SeqCst);
        log::info!("tap: interrupt playback");
        return;
    }
    // 待机/聆听态：先判断是否点中语音气泡（有录音）→ 点播回放
    if shared.state() == ST_OFF || shared.state() == ST_LISTEN {
        let hit_voice = {
            let hits = shared.hits.lock().unwrap();
            hits
                .iter()
                .find(|hb| hb.has_voice && y >= hb.y0 && y <= hb.y1)
                .and_then(|hb| {
                    let hh = shared.history.lock().unwrap();
                    hh.get(hb.idx).and_then(|m| m.audio.clone())
                })
        };
        if let Some(name) = hit_voice {
            *shared.voice_req.lock().unwrap() = Some(name);
            shared.set_state(ST_SPEAK);
            log::info!("tap: 点播语音气泡");
            return;
        }
    }
    // 其他：上半屏向上翻（看更早），下半屏向下翻（回到更新）
    let h = shared.screen_h.load(Ordering::Relaxed) as f32;
    if h <= 0.0 {
        return;
    }
    if y < h / 2.0 {
        let mut s = shared.scroll.lock().unwrap();
        *s += 1;
        log::info!("scroll up -> {}", *s);
    } else {
        let mut s = shared.scroll.lock().unwrap();
        if *s > 0 {
            *s -= 1;
        }
        log::info!("scroll down -> {}", *s);
    }
}

// ============ 录音线程（常驻 + VAD，录音不中断）============
fn spawn_record(shared: Arc<Shared>, tx: mpsc::Sender<(u64, Vec<u8>)>) {
    std::thread::spawn(move || {
        let vm = match JavaVM::singleton() {
            Ok(v) => v,
            Err(e) => {
                shared.set_state(ST_ERROR);
                log::error!("vm: {}", e);
                return;
            }
        };
        let _: Result<(), AppErr> = vm.attach_current_thread(|env| record_thread(env, &shared, &tx));
    });
}

fn record_thread(
    env: &mut jni::Env,
    shared: &Arc<Shared>,
    tx: &mpsc::Sender<(u64, Vec<u8>)>,
) -> Result<(), AppErr> {
    // 等权限：AudioRecord 初始化失败就重试
    let rec = loop {
        match setup_record(env, shared) {
            Ok(r) => break r,
            Err(_) => std::thread::sleep(Duration::from_millis(500)),
        }
    };
    log::info!("AudioRecord ready (VOICE_COMMUNICATION)");
    env.call_method(&rec, jni_str!("startRecording"), jni_sig!("()V"), &[])?;

    let chunk_size = RATE_REC as usize * 2 / 8; // 125ms
    let arr = env.new_byte_array(chunk_size)?;

    let mut voice_start: Option<Instant> = None;
    let mut silence_start: Option<Instant> = None;

    loop {
        let n = env
            .call_method(
                &rec,
                jni_str!("read"),
                jni_sig!("([BII)I"),
                &[
                    JValue::from(&arr),
                    JValue::Int(0),
                    JValue::Int(chunk_size as i32),
                ],
            )?
            .i()?;
        if n <= 0 {
            continue;
        }
        let mut buf: Vec<u8> = vec![0u8; n as usize];
        let buf_i8 =
            unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut i8, n as usize) };
        env.get_byte_array_region(&arr, 0, buf_i8)?;

        // 停止状态：丢弃音频，安静等待（不做 VAD、不入队）
        if !shared.enabled() {
            voice_start = None;
            silence_start = None;
            shared.sentence.lock().unwrap().clear();
            continue;
        }

        // 对讲开启：始终 VAD（思考/播报期间录音也不中断，句子排队处理）
        let rms = calc_rms(&buf);
        if rms >= VAD_THRESHOLD {
            if voice_start.is_none() {
                voice_start = Some(Instant::now());
                shared.sentence.lock().unwrap().clear();
            }
            silence_start = None;
            shared.sentence.lock().unwrap().extend_from_slice(&buf);
        } else if voice_start.is_some() {
            let sil = *silence_start.get_or_insert(Instant::now());
            let total_ms = voice_start.unwrap().elapsed().as_millis();
            let force = total_ms >= MAX_SENTENCE_MS;
            if sil.elapsed().as_millis() >= SILENCE_MS || force {
                voice_start = None;
                silence_start = None;
                let pcm = std::mem::take(&mut *shared.sentence.lock().unwrap());
                let min_bytes = (MIN_SENTENCE_MS as usize * RATE_REC as usize * 2) / 1000;
                if pcm.len() >= min_bytes {
                    log::info!("句子结束: {}ms, {} bytes (入队)", total_ms, pcm.len());
                    let gen = shared.gen();
                    let _ = tx.send((gen, pcm));
                }
            }
        }
    }
}

fn calc_rms(buf: &[u8]) -> f32 {
    if buf.len() < 2 {
        return 0.0;
    }
    let n = buf.len() / 2;
    let mut sum = 0f64;
    for i in 0..n {
        let s = i16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]) as f64;
        sum += s * s;
    }
    (sum / n as f64).sqrt() as f32
}

fn setup_record<'local>(
    env: &mut jni::Env<'local>,
    shared: &Shared,
) -> Result<JObject<'local>, AppErr> {
    // 蓝牙 SCO（尽力而为，失败不阻断）
    if let Ok(am) = get_audio_manager(env, shared.activity) {
        start_sco(env, &am);
    }

    let rec_class = env.find_class(jni_str!("android/media/AudioRecord"))?;
    let min = env
        .call_static_method(
            &rec_class,
            jni_str!("getMinBufferSize"),
            jni_sig!("(III)I"),
            &[
                JValue::Int(RATE_REC),
                JValue::Int(16), // CHANNEL_IN_MONO
                JValue::Int(2),  // ENCODING_PCM_16BIT
            ],
        )?
        .i()?;
    let buf_size = min.max(4096);

    let rec = env.new_object(
        &rec_class,
        jni_sig!("(IIIII)V"),
        &[
            JValue::Int(7), // VOICE_COMMUNICATION（自动路由蓝牙 SCO 麦克风）
            JValue::Int(RATE_REC),
            JValue::Int(16),
            JValue::Int(2),
            JValue::Int(buf_size),
        ],
    )?;

    let state = env
        .call_method(&rec, jni_str!("getState"), jni_sig!("()I"), &[])?
        .i()?;
    if state != 1 {
        return Err("AudioRecord 初始化失败（等麦克风权限）".into());
    }
    Ok(rec)
}

// ============ 单 worker 串行处理（ASR → chat → TTS → 播报）============
fn spawn_worker(shared: Arc<Shared>, rx: mpsc::Receiver<(u64, Vec<u8>)>) {
    std::thread::spawn(move || {
        let vm = match JavaVM::singleton() {
            Ok(v) => v,
            Err(e) => {
                shared.set_state(ST_ERROR);
                log::error!("vm: {}", e);
                return;
            }
        };
        let _: Result<(), AppErr> = vm.attach_current_thread(|env| worker_loop(env, &shared, rx));
    });
}

// ============ 点播线程：播放历史录音（需求12）============
fn spawn_voice_player(shared: Arc<Shared>) {
    std::thread::spawn(move || {
        let vm = match JavaVM::singleton() {
            Ok(v) => v,
            Err(_) => return,
        };
        let _: Result<(), AppErr> =
            vm.attach_current_thread(|env| voice_player_loop(env, &shared));
    });
}

fn voice_player_loop(env: &mut jni::Env, shared: &Arc<Shared>) -> Result<(), AppErr> {
    loop {
        let req = { shared.voice_req.lock().unwrap().take() };
        if let Some(name) = req {
            let path = format!("{}/{}", voice_dir(shared), name);
            match std::fs::read(&path) {
                Ok(wav) if wav.len() > 44 => {
                    log::info!("点播播放: {}", name);
                    shared.interrupt.store(false, Ordering::SeqCst);
                    let _ = play_pcm_at(env, shared, &wav[44..], RATE_REC);
                    shared.set_state(if shared.enabled() { ST_LISTEN } else { ST_OFF });
                }
                _ => {
                    *shared.notice.lock().unwrap() = "录音文件已丢失".to_string();
                    std::thread::sleep(Duration::from_secs(1));
                    shared.notice.lock().unwrap().clear();
                }
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn worker_loop(
    env: &mut jni::Env,
    shared: &Arc<Shared>,
    rx: mpsc::Receiver<(u64, Vec<u8>)>,
) -> Result<(), AppErr> {
    // 串行消费队列：一个时刻只处理一句，只播出一个声音
    for (gen, pcm) in rx {
        if gen != shared.gen() {
            continue; // 陈旧句子（已停止/重启过），丢弃
        }
        if !shared.enabled() {
            continue;
        }
        shared.set_state(ST_THINK);
        match net_pipeline(shared, &pcm) {
            Ok((text, reply, pcm_out)) => {
                let voice = save_voice(shared, &pcm);
                shared.push_history(0, &text, voice);
                shared.push_history(1, &reply, None);
                if shared.enabled() {
                    let _ = play_pcm(env, shared, &pcm_out);
                }
            }
            Err(e) => {
                log::error!("pipeline: {}", e);
                *shared.notice.lock().unwrap() = format!("出错了：{}", e);
                std::thread::sleep(Duration::from_secs(2));
                shared.notice.lock().unwrap().clear();
            }
        }
        shared.set_state(if shared.enabled() { ST_LISTEN } else { ST_OFF });
    }
    Ok(())
}

fn net_pipeline(shared: &Shared, pcm: &[u8]) -> Result<(String, String, Vec<u8>), AppErr> {
    let wav = pcm_to_wav(pcm, RATE_REC as u32);
    let text = asr(&wav)?;
    let text = text.trim().to_string();
    if text.is_empty() {
        return Err("没听清，请再说一次".into());
    }
    log::info!("ASR -> {}", text);
    // 上下文：滚动窗口取最近 N 条（需求6：压缩上下文防爆炸）
    let ctx: Vec<Msg> = {
        let h = shared.history.lock().unwrap();
        h.iter().rev().take(CONTEXT_MAX).rev().cloned().collect()
    };
    let reply = chat(&text, &ctx)?;
    log::info!("chat -> {}", reply);
    let pcm_out = tts(&reply)?;
    Ok((text, reply, pcm_out))
}

fn pcm_to_wav(pcm: &[u8], rate: u32) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}

// ============ 录音文件保存（需求12：语音消息可点播）============
fn voice_dir(shared: &Shared) -> String {
    let dir = shared
        .hist_path
        .rsplit_once('/')
        .map(|(d, _)| d)
        .unwrap_or(".");
    format!("{}/voice", dir)
}

fn save_voice(shared: &Shared, pcm: &[u8]) -> Option<String> {
    let dir = voice_dir(shared);
    std::fs::create_dir_all(&dir).ok()?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let name = format!("v{}.wav", ts);
    let path = format!("{}/{}", dir, name);
    let wav = pcm_to_wav(pcm, RATE_REC as u32);
    std::fs::write(&path, wav).ok()?;
    let ms = pcm.len() * 1000 / (RATE_REC as usize * 2);
    log::info!("保存录音 {} ({}ms)", name, ms);
    Some(name)
}

fn asr(wav: &[u8]) -> Result<String, AppErr> {
    let boundary = "HermesWatchBoundary7";
    let mut body = Vec::with_capacity(wav.len() + 256);
    body.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n");
    body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{}--\r\n", boundary).as_bytes());

    let resp = ureq::post(ASR_URL)
        .set("Authorization", &format!("Bearer {}", API_KEY))
        .set(
            "Content-Type",
            &format!("multipart/form-data; boundary={}", boundary),
        )
        .timeout(Duration::from_secs(60))
        .send_bytes(&body)
        .map_err(|e| format!("ASR 网络: {}", e))?;
    let txt = resp.into_string().map_err(|e| format!("ASR 读取: {}", e))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("ASR json: {}", e))?;
    Ok(v["text"].as_str().unwrap_or("").to_string())
}

fn chat(text: &str, history: &[Msg]) -> Result<String, AppErr> {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    messages.push(serde_json::json!({"role": "system", "content": SYSTEM_PROMPT}));
    for m in history {
        let role = if m.role == 0 { "user" } else { "assistant" };
        messages.push(serde_json::json!({"role": role, "content": m.text}));
    }
    messages.push(serde_json::json!({"role": "user", "content": text}));

    let body = serde_json::json!({
        "model": MODEL,
        "messages": messages,
    });
    let resp = ureq::post(CHAT_URL)
        .set("Authorization", &format!("Bearer {}", API_KEY))
        .set("Content-Type", "application/json")
        .timeout(Duration::from_secs(120))
        .send_bytes(body.to_string().as_bytes())
        .map_err(|e| format!("chat 网络: {}", e))?;
    let txt = resp.into_string().map_err(|e| format!("chat 读取: {}", e))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("chat json: {}", e))?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "chat 无回复".into())
}

fn tts(text: &str) -> Result<Vec<u8>, AppErr> {
    let body = serde_json::json!({
        "text": text,
        "voice_id": VOICE_ID,
        "format": "pcm",
        "filter_markdown": true,
    });
    let resp = ureq::post(TTS_URL)
        .set("Authorization", &format!("Bearer {}", API_KEY))
        .set("Content-Type", "application/json")
        .timeout(Duration::from_secs(90))
        .send_bytes(body.to_string().as_bytes())
        .map_err(|e| format!("TTS 网络: {}", e))?;
    let mut out = Vec::new();
    resp.into_reader()
        .read_to_end(&mut out)
        .map_err(|e| format!("TTS 读取: {}", e))?;
    Ok(out)
}

// ============ 播放（蓝牙 SCO + 可打断）============
fn play_pcm(env: &mut jni::Env, shared: &Shared, pcm: &[u8]) -> Result<(), AppErr> {
    play_pcm_at(env, shared, pcm, RATE_PLAY)
}

fn play_pcm_at(
    env: &mut jni::Env,
    shared: &Shared,
    pcm: &[u8],
    rate: i32,
) -> Result<(), AppErr> {
    let _guard = shared.play_lock.lock().unwrap(); // 全局单声音互斥
    shared.set_state(ST_SPEAK);
    shared.interrupt.store(false, Ordering::SeqCst);

    // 蓝牙 SCO
    if let Ok(am) = get_audio_manager(env, shared.activity) {
        start_sco(env, &am);
    }

    let at_class = env.find_class(jni_str!("android/media/AudioTrack"))?;
    let min = env
        .call_static_method(
            &at_class,
            jni_str!("getMinBufferSize"),
            jni_sig!("(III)I"),
            &[
                JValue::Int(rate),
                JValue::Int(4), // CHANNEL_OUT_MONO
                JValue::Int(2), // ENCODING_PCM_16BIT
            ],
        )?
        .i()?;
    let buf = min.max(4096);

    let at = env.new_object(
        &at_class,
        jni_sig!("(IIIIII)V"),
        &[
            JValue::Int(0), // STREAM_VOICE_CALL（走蓝牙 SCO）
            JValue::Int(rate),
            JValue::Int(4),
            JValue::Int(2),
            JValue::Int(buf),
            JValue::Int(1), // MODE_STREAM
        ],
    )?;
    env.call_method(&at, jni_str!("play"), jni_sig!("()V"), &[])?;

    let frame = rate as usize * 2 / 10; // 100ms
    let mut off = 0usize;
    while off < pcm.len() {
        if shared.interrupt.load(Ordering::SeqCst) {
            log::info!("playback interrupted");
            break;
        }
        let end = (off + frame).min(pcm.len());
        let chunk = &pcm[off..end];
        let arr = env.new_byte_array(chunk.len())?;
        let chunk_i8 =
            unsafe { std::slice::from_raw_parts(chunk.as_ptr() as *const i8, chunk.len()) };
        env.set_byte_array_region(&arr, 0, chunk_i8)?;
        env.call_method(
            &at,
            jni_str!("write"),
            jni_sig!("([BII)I"),
            &[
                JValue::from(&arr),
                JValue::Int(0),
                JValue::Int(chunk.len() as i32),
            ],
        )?;
        off = end;
    }

    env.call_method(&at, jni_str!("stop"), jni_sig!("()V"), &[])?;
    env.call_method(&at, jni_str!("release"), jni_sig!("()V"), &[])?;
    Ok(())
}

// ============ 蓝牙 SCO 辅助 ============
fn get_audio_manager<'local>(
    env: &mut jni::Env<'local>,
    activity: usize,
) -> Result<JObject<'local>, AppErr> {
    let activity = unsafe { JObject::from_raw(env, activity as jobject) };
    let svc = env.new_string("audio")?;
    let am = env
        .call_method(
            &activity,
            jni_str!("getSystemService"),
            jni_sig!("(Ljava/lang/String;)Ljava/lang/Object;"),
            &[JValue::from(&svc)],
        )?
        .l()?;
    Ok(am)
}

fn start_sco(env: &mut jni::Env, am: &JObject) {
    let _ = env.call_method(am, jni_str!("startBluetoothSco"), jni_sig!("()V"), &[]);
    let _ = env.call_method(
        am,
        jni_str!("setBluetoothScoOn"),
        jni_sig!("(Z)V"),
        &[JValue::Bool(true)],
    );
}

// ============ 权限 + 防 CPU 睡眠（需求7）============
fn request_setup(app: &AndroidApp) {
    let activity_ptr = app.activity_as_ptr() as usize;
    app.run_on_java_main_thread(Box::new(move || {
        let vm = match JavaVM::singleton() {
            Ok(v) => v,
            Err(_) => return,
        };
        let _ = vm.attach_current_thread_for_scope(|env| -> Result<(), AppErr> {
            let activity = unsafe { JObject::from_raw(env, activity_ptr as jobject) };
            // 录音权限
            let str_class = env.find_class(jni_str!("java/lang/String"))?;
            let arr = env.new_object_array(1, &str_class, JObject::null())?;
            let perm = env.new_string("android.permission.RECORD_AUDIO")?;
            env.set_object_array_element(&arr, 0, &perm)?;
            env.call_method(
                &activity,
                jni_str!("requestPermissions"),
                jni_sig!("([Ljava/lang/String;I)V"),
                &[JValue::from(&arr), JValue::Int(0)],
            )?;
            // 部分唤醒锁：屏幕熄了 CPU 继续跑，录音/处理不被冻结
            let _ = acquire_wake_lock(env, &activity);
            Ok(())
        });
    }));
}

fn acquire_wake_lock(env: &mut jni::Env, activity: &JObject) -> Result<(), AppErr> {
    let svc = env.new_string("power")?;
    let pm = env
        .call_method(
            activity,
            jni_str!("getSystemService"),
            jni_sig!("(Ljava/lang/String;)Ljava/lang/Object;"),
            &[JValue::from(&svc)],
        )?
        .l()?;
    let tag = env.new_string("hermes_watch:keep")?;
    let wl = env
        .call_method(
            &pm,
            jni_str!("newWakeLock"),
            jni_sig!("(ILjava/lang/String;)Landroid/os/PowerManager$WakeLock;"),
            &[JValue::Int(1), JValue::from(&tag)], // 1 = PARTIAL_WAKE_LOCK
        )?
        .l()?;
    env.call_method(&wl, jni_str!("acquire"), jni_sig!("()V"), &[])?;
    log::info!("wake lock acquired");
    Ok(())
}

// ============ 渲染 ============
fn render(window: &NativeWindow, shared: &Shared) {
    if let Ok(mut guard) = window.lock(None) {
        let w = guard.width() as usize;
        let h = guard.height() as usize;
        let stride = guard.stride() as usize; // 注意：stride 单位是「像素」，不是字节
        shared.screen_h.store(h as u32, Ordering::Relaxed);
        if let Some(bytes) = guard.bytes() {
            draw_frame(bytes, w, h, stride, shared);
        }
    }
}

// 状态点颜色（需求2：绿=在线等待 / 红=在听 / 蓝=思考回答 / 灰=离线）
fn state_color(state: u8) -> (u8, u8, u8) {
    match state {
        ST_OFF => (60, 190, 100),    // 绿：在线等待
        ST_LISTEN => (225, 75, 70),  // 红：在听
        ST_THINK => (70, 130, 240),  // 蓝：思考
        ST_SPEAK => (70, 130, 240),  // 蓝：回答
        ST_ERROR => (140, 145, 155), // 灰：离线/错误
        _ => (180, 180, 180),
    }
}

fn state_label(state: u8) -> &'static str {
    match state {
        ST_OFF => "在线",
        ST_LISTEN => "在听",
        ST_THINK => "思考中",
        ST_SPEAK => "回答中",
        ST_ERROR => "离线",
        _ => "",
    }
}

fn draw_frame(
    bytes: &mut [std::mem::MaybeUninit<u8>],
    w: usize,
    h: usize,
    stride: usize,
    shared: &Shared,
) {
    let state = shared.state();
    let cx = w as f32 / 2.0;
    let bg = (0x0du8, 0x0eu8, 0x12u8); // 深色背景
    let (cr, cg, cb) = state_color(state);

    // 1. 背景
    for y in 0..h {
        for x in 0..w {
            let idx = (y * stride + x) * 4;
            bytes[idx].write(bg.0);
            bytes[idx + 1].write(bg.1);
            bytes[idx + 2].write(bg.2);
            bytes[idx + 3].write(0xFF);
        }
    }

    // 2. 状态点：右下角（圆屏内安全位置）
    let dot_x = w as f32 - 78.0;
    let dot_y = h as f32 - 70.0;
    let dot_r = 8.0;
    let d_lo_x = (dot_x - 12.0).max(0.0) as usize;
    let d_hi_x = ((dot_x + 12.0) as usize).min(w);
    let d_lo_y = (dot_y - 12.0).max(0.0) as usize;
    let d_hi_y = ((dot_y + 12.0) as usize).min(h);
    for y in d_lo_y..d_hi_y {
        for x in d_lo_x..d_hi_x {
            let dx = x as f32 - dot_x;
            let dy = y as f32 - dot_y;
            if dx * dx + dy * dy <= dot_r * dot_r {
                let idx = (y * stride + x) * 4;
                bytes[idx].write(cr);
                bytes[idx + 1].write(cg);
                bytes[idx + 2].write(cb);
                bytes[idx + 3].write(0xFF);
            }
        }
    }

    // 3. 顶部提示（下键切换）＋ 标题
    let hint = if state == ST_OFF {
        "按手表下键开始对讲"
    } else {
        "按手表下键停止"
    };
    draw_text_block(
        bytes, w, h, stride, hint, cx, 18.0, w as f32 * 0.9, 22.0, (150, 160, 175), 1,
    );

    // 4. 临时提示（错误）
    let notice = shared.notice.lock().unwrap().clone();
    if !notice.is_empty() {
        draw_text_block(
            bytes, w, h, stride, &notice, cx, 44.0, w as f32 * 0.9, 22.0, (235, 120, 110), 2,
        );
    }

    // 5. 气泡聊天记录（从底部往上，最新在底）
    let hist = shared.history.lock().unwrap();
    let scroll = *shared.scroll.lock().unwrap();
    let total = hist.len();
    let end = total.saturating_sub(scroll * MAX_BUBBLES);
    let start = end.saturating_sub(MAX_BUBBLES);
    let slice: Vec<Msg> = hist[start..end].to_vec();
    let max_w = (w as f32) * 0.74;
    let mut bottom = dot_y - 8.0 - 14.0; // 状态行上方
    let mut hits_v: Vec<BubbleHit> = Vec::new();
    for (i, msg) in slice.iter().enumerate().rev() {
        if msg.text.is_empty() {
            continue;
        }
        let prev_bottom = bottom;
        let top = draw_bubble(
            bytes, w, h, stride, &msg.text, 40.0, msg.role == 0, msg.audio.is_some(),
            bottom, max_w, 2,
        );
        if top < 40.0 {
            break; // 顶部提示/标题下方，放不下了
        }
        hits_v.push(BubbleHit {
            idx: start + i,
            y0: top,
            y1: prev_bottom,
            has_voice: msg.audio.is_some(),
        });
        bottom = top - 8.0;
    }
    *shared.hits.lock().unwrap() = hits_v;
    drop(hist);
    drop(shared.scroll.lock().unwrap());

    // 6. 空历史提示
    if total == 0 {
        draw_text_block(
            bytes, w, h, stride,
            "还没有聊天记录。\n按下键开始，说一句试试。",
            cx, h as f32 * 0.40, max_w, 34.0, (180, 190, 205), 2,
        );
    }

    // 7. 状态文字（状态点左侧，小字）
    let label = state_label(state);
    let tw = text_width(font(), PxScale::from(20.0), label);
    let lx = dot_x - dot_r - 6.0 - tw;
    blit_text(bytes, w, h, stride, label, lx, dot_y + 6.0, 20.0, (cr, cg, cb));
}

// 画一个气泡：返回气泡顶部 y
fn draw_bubble(
    bytes: &mut [std::mem::MaybeUninit<u8>],
    w: usize,
    h: usize,
    stride: usize,
    text: &str,
    px: f32,
    is_user: bool,
    has_voice: bool,
    bottom: f32,
    max_w: f32,
    max_lines: usize,
) -> f32 {
    let f = font();
    let scale = PxScale::from(px);
    let scaled = f.as_scaled(scale);
    let mut lines = wrap_text(f, scale, text, max_w - 20.0);
    let mut truncated = false;
    if lines.len() > max_lines {
        lines.truncate(max_lines);
        truncated = true;
    }
    if truncated {
        if let Some(last) = lines.last_mut() {
            last.push('…');
        }
    }
    let line_h = px * 1.4;
    let pad = 7.0;
    let bubble_h = lines.len() as f32 * line_h + pad * 2.0;
    let (x0, x1) = if is_user {
        (w as f32 - 12.0 - max_w, w as f32 - 12.0)
    } else {
        (12.0, 12.0 + max_w)
    };
    let y0 = bottom - bubble_h;
    let y1 = bottom;
    let (bg, fg) = if is_user {
        ((40u8, 90u8, 160u8), (235u8, 240u8, 248u8)) // 蓝底白字
    } else {
        ((38u8, 44u8, 56u8), (222u8, 228u8, 238u8)) // 深灰底浅字
    };
    fill_round_rect(bytes, w, h, stride, x0, y0, x1, y1, 11.0, bg);
    if has_voice {
        // 右上角播放三角：表示可点按回放这段录音
        draw_play_triangle(bytes, w, h, stride, x1 - 18.0, y0 + 16.0, fg);
    }
    let ascent = scaled.ascent();
    let text_x = x0 + pad;
    let mut ty = y0 + pad + ascent;
    for line in &lines {
        blit_text(bytes, w, h, stride, line, text_x, ty, px, fg);
        ty += line_h;
    }
    y0
}

fn draw_play_triangle(
    bytes: &mut [std::mem::MaybeUninit<u8>],
    w: usize,
    h: usize,
    stride: usize,
    cx: f32,
    cy: f32,
    color: (u8, u8, u8),
) {
    let r = 8.0f32;
    for dy in -9i32..=9i32 {
        let y = cy + dy as f32;
        if y < 0.0 || y >= h as f32 {
            continue;
        }
        for dx in -9i32..=9i32 {
            let x = cx + dx as f32;
            if x < 0.0 || x >= w as f32 {
                continue;
            }
            let lx = dx as f32;
            let ly = dy as f32;
            // 向右等腰三角：顶点 (r,0)，底边 x=-r
            if lx >= -r && lx <= r && ly.abs() <= (r - lx) / 2.0 {
                let idx = (y as usize * stride + x as usize) * 4;
                bytes[idx].write(color.0);
                bytes[idx + 1].write(color.1);
                bytes[idx + 2].write(color.2);
                bytes[idx + 3].write(0xFF);
            }
        }
    }
}

fn fill_round_rect(
    bytes: &mut [std::mem::MaybeUninit<u8>],
    w: usize,
    h: usize,
    stride: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    rad: f32,
    color: (u8, u8, u8),
) {
    let xi0 = x0.max(0.0) as usize;
    let xi1 = (x1 as usize).min(w);
    let yi0 = y0.max(0.0) as usize;
    let yi1 = (y1 as usize).min(h);
    for y in yi0..yi1 {
        for x in xi0..xi1 {
            if in_round_rect(x as f32, y as f32, x0, y0, x1, y1, rad) {
                let idx = (y * stride + x) * 4;
                bytes[idx].write(color.0);
                bytes[idx + 1].write(color.1);
                bytes[idx + 2].write(color.2);
                bytes[idx + 3].write(0xFF);
            }
        }
    }
}

fn in_round_rect(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32, rad: f32) -> bool {
    let l = x0 + rad;
    let r = x1 - rad;
    let t = y0 + rad;
    let b = y1 - rad;
    if px >= x0 && px <= x1 && py >= t && py <= b {
        return true;
    }
    if py >= y0 && py <= y1 && px >= l && px <= r {
        return true;
    }
    let cx = if px < l {
        l
    } else if px > r {
        r
    } else {
        px
    };
    let cy = if py < t {
        t
    } else if py > b {
        b
    } else {
        py
    };
    let dx = px - cx;
    let dy = py - cy;
    dx * dx + dy * dy <= rad * rad
}

fn draw_text_block(
    bytes: &mut [std::mem::MaybeUninit<u8>],
    w: usize,
    h: usize,
    stride: usize,
    text: &str,
    cx: f32,
    top: f32,
    max_w: f32,
    px: f32,
    color: (u8, u8, u8),
    max_lines: usize,
) {
    if text.is_empty() {
        return;
    }
    let f = font();
    let scale = PxScale::from(px);
    let scaled = f.as_scaled(scale);
    let line_height = px * 1.4;
    let ascent = scaled.ascent();
    let lines = wrap_text(f, scale, text, max_w);
    let lines: Vec<&str> = lines.iter().map(|s| s.as_str()).take(max_lines).collect();

    for (li, line) in lines.iter().enumerate() {
        let line_w = text_width(f, scale, line);
        let x = cx - line_w / 2.0;
        let y = top + li as f32 * line_height + ascent; // baseline
        blit_text(bytes, w, h, stride, line, x, y, px, color);
    }
}

// 左对齐绘制单行文本，返回结束 x 坐标
fn blit_text(
    bytes: &mut [std::mem::MaybeUninit<u8>],
    w: usize,
    h: usize,
    stride: usize,
    text: &str,
    mut x: f32,
    y: f32,
    px: f32,
    color: (u8, u8, u8),
) -> f32 {
    let f = font();
    let scale = PxScale::from(px);
    let scaled = f.as_scaled(scale);
    for ch in text.chars() {
        let gid = scaled.glyph_id(ch);
        let glyph = gid.with_scale_and_position(scale, point(x, y));
        if let Some(outlined) = f.outline_glyph(glyph) {
            let bounds = outlined.px_bounds(); // draw 回调给的是字形局部坐标，需加回偏移
            outlined.draw(|gx, gy, cov| {
                let xi = (bounds.min.x + gx as f32) as usize;
                let yi = (bounds.min.y + gy as f32) as usize;
                if xi >= w || yi >= h || cov <= 0.0 {
                    return;
                }
                let idx = (yi * stride + xi) * 4;
                let a = (cov.clamp(0.0, 1.0) * 255.0) as u32;
                unsafe {
                    let dr = bytes[idx].assume_init() as u32;
                    let dg = bytes[idx + 1].assume_init() as u32;
                    let db = bytes[idx + 2].assume_init() as u32;
                    let r = ((color.0 as u32 * a + dr * (255 - a)) / 255) as u8;
                    let g = ((color.1 as u32 * a + dg * (255 - a)) / 255) as u8;
                    let b = ((color.2 as u32 * a + db * (255 - a)) / 255) as u8;
                    bytes[idx].write(r);
                    bytes[idx + 1].write(g);
                    bytes[idx + 2].write(b);
                    bytes[idx + 3].write(0xFF);
                }
            });
        }
        x += scaled.h_advance(gid);
    }
    x
}

fn text_width(f: &FontVec, scale: PxScale, text: &str) -> f32 {
    let scaled = f.as_scaled(scale);
    text.chars().map(|c| scaled.h_advance(scaled.glyph_id(c))).sum()
}

fn wrap_text(f: &FontVec, scale: PxScale, text: &str, max_w: f32) -> Vec<String> {
    let scaled = f.as_scaled(scale);
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0.0f32;
    for ch in text.chars() {
        if ch == '\n' {
            lines.push(std::mem::take(&mut cur));
            cur_w = 0.0;
            continue;
        }
        let adv = scaled.h_advance(scaled.glyph_id(ch));
        if cur_w + adv > max_w && !cur.is_empty() {
            lines.push(std::mem::take(&mut cur));
            cur_w = 0.0;
        }
        cur.push(ch);
        cur_w += adv;
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}