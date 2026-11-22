#pragma once
/* Cau hinh model. Bo model chon trong menuconfig (ESP32-S3 Infer -> Bo model); main/CMakeLists.txt
 * nhung checkpoints/<model>/ va dinh nghia MODEL_* tu checkpoints/<model>/config.json */
#include "sdkconfig.h"
#include "vocab.h"

#define VOCAB_DATA       vocab            /* vocab.cc: vocab[k] co token id k+2 */
#define VOCAB_LEN        vocab_len

/* Arena = vung nho tensor trong PSRAM, do bang arena_used_bytes() (log luc boot) + du phong */
#if CONFIG_INFER_MODEL_BASELINE
#define DET_ARENA_KB     2048   /* dung 1502 KB (conv1 240x320x16 int8) */
#else
#define DET_ARENA_KB     3840   /* dung 3691 KB: PAD 120x160x96 -> 122x162x96 */
#endif
#define TXT_ARENA_KB     64

#define CONF_THRESH      ((float)(MODEL_CONF_THRESHOLD))
#define NMS_IOU          ((float)(MODEL_NMS_IOU))
#define CENTER_SCALE     ((float)(MODEL_CENTER_SCALE))
#define CENTER_BIAS      ((float)(MODEL_CENTER_BIAS))
#define TOPK_CLASSES     (MODEL_TOPK_CLASSES)
#define MAX_DETS         (MODEL_MAX_DETECTIONS)

/* Hop cac op cua hai bo model (doc tu file .tflite). Doi model -> AllocateTensors loi se bao op thieu.
 * DEPTHWISE_CONV_2D dung kernel rieng (dw_conv.cc): kernel goc chay reference khi dilation > 1 */
#define RESOLVER_SIZE    10
#define REGISTER_OPS(r) do { \
    (r).AddConv2D(); (r).AddDepthwiseConv2D(Register_DEPTHWISE_CONV_2D_ESPNN_DILATED()); (r).AddAdd(); \
    (r).AddPad(); (r).AddConcatenation(); (r).AddMaxPool2D();                            \
    (r).AddGather(); (r).AddReshape(); (r).AddReduceMax(); (r).AddFullyConnected(); /* textcnn */ \
} while (0)
