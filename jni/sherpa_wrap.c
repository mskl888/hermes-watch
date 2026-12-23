// sherpa_wrap.c — 把 sherpa-onnx 离线 ASR + TTS 封装成极简函数，供 Rust 侧 FFI 调用。
// 只跑 SenseVoice（识别）+ VITS piper 中文（朗读）；复杂的结构体初始化全部收敛在本文件。
#include "c-api.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <dirent.h>

// 创建识别器。model_dir 目录下须有 model.int8.onnx 和 tokens.txt。
// threads = 后端线程数（手表低算力建议 1~2）。失败返回 NULL。
void *sherpa_asr_new(const char *model_dir, int threads) {
    char model[512], tokens[512];
    snprintf(model, sizeof(model), "%s/model.int8.onnx", model_dir);
    snprintf(tokens, sizeof(tokens), "%s/tokens.txt", model_dir);

    SherpaOnnxOfflineRecognizerConfig config;
    memset(&config, 0, sizeof(config));
    config.feat_config.sample_rate = 16000;
    config.feat_config.feature_dim = 80;
    config.model_config.sense_voice.model = model;
    config.model_config.sense_voice.language = "auto";
    config.model_config.sense_voice.use_itn = 1;
    config.model_config.tokens = tokens;
    config.model_config.num_threads = threads;
    config.model_config.provider = "cpu";
    config.model_config.debug = 0;
    config.decoding_method = "greedy_search";

    return (void *)SherpaOnnxCreateOfflineRecognizer(&config);
}

// 转写一段音频。samples: float PCM 单声道 [-1,1]；n: 样本数；sample_rate: 采样率（内部自动重采样）。
// 返回新 malloc 的 UTF-8 文本，用 sherpa_asr_free_text 释放；失败返回 NULL。
char *sherpa_asr_transcribe(void *handle, const float *samples, int n, int sample_rate) {
    const SherpaOnnxOfflineRecognizer *rec = (const SherpaOnnxOfflineRecognizer *)handle;
    const SherpaOnnxOfflineStream *stream = SherpaOnnxCreateOfflineStream(rec);
    SherpaOnnxAcceptWaveformOffline(stream, sample_rate, samples, n);
    SherpaOnnxDecodeOfflineStream(rec, stream);
    const SherpaOnnxOfflineRecognizerResult *r = SherpaOnnxGetOfflineStreamResult(stream);
    char *text = NULL;
    if (r != NULL && r->text != NULL) {
        text = strdup(r->text);
    }
    if (r != NULL) SherpaOnnxDestroyOfflineRecognizerResult(r);
    SherpaOnnxDestroyOfflineStream(stream);
    return text;
}

void sherpa_asr_free_text(char *text) {
    if (text) free(text);
}

// ============ 离线 TTS（VITS piper zh_CN 中文，22050Hz 单说话人）============

// 创建朗读器。tts_dir 目录下须有：
//   任意一个 *.onnx（VITS piper 中文模型，音色可换）、tokens.txt、lexicon.txt、date/number/phone.fst
// threads = 后端线程数。失败返回 NULL。
void *sherpa_tts_new(const char *tts_dir, int threads) {
    // 自动发现目录里的 .onnx 模型文件，换音色只换文件、不用改代码
    char model[512] = {0};
    DIR *d = opendir(tts_dir);
    if (d != NULL) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            size_t len = strlen(e->d_name);
            if (len > 5 && strcmp(e->d_name + len - 5, ".onnx") == 0) {
                snprintf(model, sizeof(model), "%s/%s", tts_dir, e->d_name);
                break;
            }
        }
        closedir(d);
    }
    if (model[0] == '\0') return NULL;

    char tokens[512], lexicon[512], fars[1024];
    snprintf(tokens, sizeof(tokens), "%s/tokens.txt", tts_dir);
    snprintf(lexicon, sizeof(lexicon), "%s/lexicon.txt", tts_dir);
    snprintf(fars, sizeof(fars), "%s/date.fst,%s/number.fst,%s/phone.fst",
             tts_dir, tts_dir, tts_dir);

    SherpaOnnxOfflineTtsConfig config;
    memset(&config, 0, sizeof(config));
    config.model.vits.model = model;
    config.model.vits.tokens = tokens;
    config.model.vits.lexicon = lexicon;
    config.model.vits.noise_scale = 0.667f;
    config.model.vits.noise_scale_w = 0.8f;
    config.model.vits.length_scale = 1.0f;
    config.model.num_threads = threads;
    config.model.provider = "cpu";
    config.model.debug = 0;
    config.rule_fars = fars;          // 数字/日期/电话 文本规范化规则
    config.max_num_sentences = 2;

    return (void *)SherpaOnnxCreateOfflineTts(&config);
}

// 合成一段话。text: UTF-8 中文/文本；speed: 语速（1.0 正常，>1 快）。
// 成功返回新 malloc 的 float 样本（单声道 [-1,1]），长度/采样率经 out_n、out_rate 传出；
// 用 sherpa_tts_free_samples 释放；失败返回 NULL。
float *sherpa_tts_generate(void *handle, const char *text, float speed,
                           int *out_n, int *out_rate) {
    const SherpaOnnxOfflineTts *tts = (const SherpaOnnxOfflineTts *)handle;
    *out_n = 0;
    *out_rate = 0;
    const SherpaOnnxGeneratedAudio *a =
        SherpaOnnxOfflineTtsGenerate(tts, text, 0, speed);
    if (a == NULL || a->n <= 0) return NULL;
    float *copy = (float *)malloc((size_t)a->n * sizeof(float));
    if (copy == NULL) {
        SherpaOnnxDestroyOfflineTtsGeneratedAudio(a);
        return NULL;
    }
    memcpy(copy, a->samples, (size_t)a->n * sizeof(float));
    *out_n = a->n;
    *out_rate = a->sample_rate;
    SherpaOnnxDestroyOfflineTtsGeneratedAudio(a);
    return copy;
}

void sherpa_tts_free_samples(float *samples) {
    if (samples) free(samples);
}