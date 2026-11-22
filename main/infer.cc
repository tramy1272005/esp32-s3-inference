#include "infer.h"
#include <math.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_config.h"
#include "dw_conv.h"
#include "esp_nn_multicore.h"

/* main/CMakeLists.txt sinh 2 mang nay tu file .tflite trong checkpoints/<model>/, can hang 16 byte */
extern "C" const unsigned char det_model[], textcnn_model[];

static const char *TAG = "infer";

static tflite::MicroInterpreter *s_det, *s_txt;
static int8_t s_lut[256];             /* pixel 0..255 -> int8 da quantize */
static float s_deq[256];              /* output int8 -> float */
static float *s_grid;                 /* output detection da dequantize, H*W*(5+NUM_CLASSES) */
static det_t *s_cand;                 /* ung vien truoc NMS, H*W*TOPK_CLASSES */
static int s_grid_h, s_grid_w;

#if CONFIG_INFER_PROFILE
static tflite::MicroProfiler s_prof;   /* thoi gian tung op cua detection, in sau moi lan Invoke */
#endif

static const decode_cfg_t s_cfg = {CONF_THRESH, NMS_IOU, CENTER_SCALE, CENTER_BIAS, TOPK_CLASSES};

static tflite::MicroInterpreter *load(const unsigned char *data, int arena_kb, const char *name,
                                      tflite::MicroProfilerInterface *prof = nullptr)
{
    static tflite::MicroMutableOpResolver<RESOLVER_SIZE> ops;
    static bool ops_ready;
    if (!ops_ready) { REGISTER_OPS(ops); ops_ready = true; }
    const tflite::Model *model = tflite::GetModel(data);
    if (model->version() != TFLITE_SCHEMA_VERSION) { ESP_LOGE(TAG, "%s: sai schema version", name); return nullptr; }
    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, arena_kb * 1024, MALLOC_CAP_SPIRAM);
    if (!arena) { ESP_LOGE(TAG, "%s: khong cap phat duoc %d KB PSRAM", name, arena_kb); return nullptr; }
    auto *it = new tflite::MicroInterpreter(model, ops, arena, arena_kb * 1024, nullptr, prof);
    if (it->AllocateTensors() != kTfLiteOk) { ESP_LOGE(TAG, "%s: AllocateTensors loi (xem log op thieu)", name); return nullptr; }
    ESP_LOGI(TAG, "%s OK | arena dung %u / %d KB", name, (unsigned)it->arena_used_bytes() / 1024, arena_kb);
    return it;
}

static int elements(const TfLiteTensor *t)
{
    int n = 1;
    for (int i = 0; i < t->dims->size; i++) n *= t->dims->data[i];
    return n;
}

static bool is_shape(const TfLiteTensor *t, int n, const int *dims)
{
    if (t->dims->size != n) return false;
    for (int i = 0; i < n; i++) if (t->dims->data[i] != dims[i]) return false;
    return true;
}

/* Kiem tra hop dong input/output; sai -> bao loi thay vi ghi tran tensor hoac doc rac */
static bool check_models(void)
{
    const TfLiteTensor *in = s_det->input(0), *out = s_det->output(0);
    static const int in_dims[] = {1, IMG_H, IMG_W, 3};
    if (in->type != kTfLiteInt8 || !is_shape(in, 4, in_dims)) {
        ESP_LOGE(TAG, "detection: can input int8 1x%dx%dx3", IMG_H, IMG_W);
        return false;
    }
    if ((out->type != kTfLiteInt8 && out->type != kTfLiteFloat32) || out->dims->size != 4 ||
        out->dims->data[0] != 1 || out->dims->data[3] != 5 + NUM_CLASSES) {
        ESP_LOGE(TAG, "detection: can output int8/float32 NHWC 1xHxWx%d", 5 + NUM_CLASSES);
        return false;
    }
    const TfLiteTensor *tin = s_txt->input(0), *tout = s_txt->output(0);
    if ((tin->type != kTfLiteInt32 && tin->type != kTfLiteInt64 && tin->type != kTfLiteFloat32) ||
        elements(tin) != SEQ_LEN) {
        ESP_LOGE(TAG, "textcnn: can input %d token int32/int64/float32", SEQ_LEN);
        return false;
    }
    if ((tout->type != kTfLiteInt8 && tout->type != kTfLiteFloat32) || elements(tout) != NUM_INTENTS) {
        ESP_LOGE(TAG, "textcnn: can output %d intent int8/float32", NUM_INTENTS);
        return false;
    }
    return true;
}

int infer_init(void)
{
    /* ESP-NN chia conv/depthwise cho core con lai (ket qua giong het 1 core). Goi tu core se chay
     * Invoke (core 0: app_main va task httpd, xem main.c) */
    esp_nn_dual_core_enable();
#if CONFIG_INFER_PROFILE
    s_det = load(det_model, DET_ARENA_KB, "detection", &s_prof);
#else
    s_det = load(det_model, DET_ARENA_KB, "detection");
#endif
    s_txt = load(textcnn_model, TXT_ARENA_KB, "textcnn");
    if (!s_det || !s_txt || !check_models()) { s_det = s_txt = nullptr; return -1; }

    const TfLiteTensor *in = s_det->input(0), *out = s_det->output(0);
    for (int v = 0; v < 256; v++) {
        s_lut[v] = (int8_t)fminf(127, fmaxf(-128, roundf(v / 255.f / in->params.scale + in->params.zero_point)));
        s_deq[v] = ((v - 128) - out->params.zero_point) * out->params.scale;
    }
    s_grid_h = out->dims->data[1];
    s_grid_w = out->dims->data[2];
    s_grid = (float *)heap_caps_malloc(elements(out) * sizeof(float), MALLOC_CAP_SPIRAM);
    s_cand = (det_t *)heap_caps_malloc(s_grid_h * s_grid_w * TOPK_CLASSES * sizeof(det_t), MALLOC_CAP_SPIRAM);
    if (!s_grid || !s_cand) { ESP_LOGE(TAG, "khong cap phat duoc bo nho decode"); s_det = s_txt = nullptr; return -1; }
    ESP_LOGI(TAG, "model %s | luoi %dx%d | conf %.2f nms %.2f top-%d | vocab %d tu", MODEL_NAME,
             s_grid_h, s_grid_w, CONF_THRESH, NMS_IOU, TOPK_CLASSES, VOCAB_LEN);
    return 0;
}

static float deq(const TfLiteTensor *t, int i)
{
    return t->type == kTfLiteInt8 ? (t->data.int8[i] - t->params.zero_point) * t->params.scale : t->data.f[i];
}

int infer_detect(const uint8_t *rgb, det_t *out, int max)
{
    if (!s_det) return -1;
    int8_t *x = s_det->input(0)->data.int8;
    for (int i = 0; i < IMG_BYTES; i++) x[i] = s_lut[rgb[i]];
    TfLiteStatus st = s_det->Invoke();
#if CONFIG_INFER_PROFILE
    s_prof.LogCsv();               /* tung op, tick = us (esp_timer) */
    s_prof.LogTicksPerTagCsv();    /* cong theo loai op */
    s_prof.ClearEvents();
#endif
    if (st != kTfLiteOk) return -1;
    const TfLiteTensor *o = s_det->output(0);
    int n = elements(o);
    if (o->type == kTfLiteInt8) for (int i = 0; i < n; i++) s_grid[i] = s_deq[o->data.int8[i] + 128];
    else memcpy(s_grid, o->data.f, n * sizeof(float));
    return decode_grid(s_grid, s_grid_h, s_grid_w, &s_cfg, s_cand, out, max);
}

int infer_intent(const char *norm_q)
{
    if (!s_txt) return -1;
    int32_t ids[SEQ_LEN];
    tokenize(norm_q, VOCAB_DATA, VOCAB_LEN, ids);
    TfLiteTensor *in = s_txt->input(0);
    for (int i = 0; i < SEQ_LEN; i++) {
        if (in->type == kTfLiteInt64) in->data.i64[i] = ids[i];
        else if (in->type == kTfLiteInt32) in->data.i32[i] = ids[i];
        else in->data.f[i] = ids[i];
    }
    if (s_txt->Invoke() != kTfLiteOk) return -1;
    const TfLiteTensor *o = s_txt->output(0);
    int best = 0;
    for (int k = 1; k < NUM_INTENTS; k++) if (deq(o, k) > deq(o, best)) best = k;
    return best;
}
