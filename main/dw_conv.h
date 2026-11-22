#pragma once
#include "tensorflow/lite/micro/micro_common.h"

/* DEPTHWISE_CONV_2D int8 chay ESP-NN ca khi dilation > 1 (xem dw_conv.cc) */
TFLMRegistration Register_DEPTHWISE_CONV_2D_ESPNN_DILATED();
