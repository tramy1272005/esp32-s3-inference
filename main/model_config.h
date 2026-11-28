#pragma once
/* Cau hinh model. main/CMakeLists.txt nhung bo model duy nhat checkpoints/ov7670/
 * va dinh nghia MODEL_* tu checkpoints/ov7670/config.json */
#include "sdkconfig.h"
#include "vocab.h"

#define VOCAB_DATA       vocab            /* vocab.cc: vocab[k] co token id k+2 */
#define VOCAB_LEN        vocab_len

/* Arena = vung nho tensor trong PSRAM, do bang arena_used_bytes() (log luc boot) + du phong */
#define DET_ARENA_KB     3840   /* dung 3691 KB (do voi v13, cung graph): PAD 120x160x96 -> 122x162x96 */
#define TXT_ARENA_KB     64

#define CONF_THRESH      ((float)(MODEL_CONF_THRESHOLD))
#define NMS_IOU          ((float)(MODEL_NMS_IOU))
#define CENTER_SCALE     ((float)(MODEL_CENTER_SCALE))
#define CENTER_BIAS      ((float)(MODEL_CENTER_BIAS))
#define TOPK_CLASSES     (MODEL_TOPK_CLASSES)
#define MAX_DETS         (MODEL_MAX_DETECTIONS)

/* Op cua detection + textcnn (doc tu file .tflite); MaxPool2D con lai tu model baseline cu, khong anh huong.
 * Doi model -> AllocateTensors loi se bao op thieu.
 * DEPTHWISE_CONV_2D dung kernel rieng (dw_conv.cc): kernel goc chay reference khi dilation > 1 */
#define RESOLVER_SIZE    10
#define REGISTER_OPS(r) do { \
    (r).AddConv2D(); (r).AddDepthwiseConv2D(Register_DEPTHWISE_CONV_2D_ESPNN_DILATED()); (r).AddAdd(); \
    (r).AddPad(); (r).AddConcatenation(); (r).AddMaxPool2D();                            \
    (r).AddGather(); (r).AddReshape(); (r).AddReduceMax(); (r).AddFullyConnected(); /* textcnn */ \
} while (0)
