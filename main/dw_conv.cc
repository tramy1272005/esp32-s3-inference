/*
 * DEPTHWISE_CONV_2D int8 cho TFLite Micro: nhu kernel esp_nn cua esp-tflite-micro, them nhanh dilation > 1.
 * Kernel goc chi goi ESP-NN khi dilation = 1, con lai chay reference (v13: 4 lop dilation 2 mat 12 s / 15 s).
 *
 * Dilation d, stride 1, pad chia het cho d: tach thanh d*d conv thuong tren cac luoi con (pha py, px)
 *     in_p[Y][X] = in[d*Y + py][d*X + px]        out[d*Y + py][d*X + px] = conv(in_p, pad / d)[Y][X]
 * Moi o output dung dung cac tap/trong so nhu ban dilation -> ket qua giong tung bit, nhung chay bang ESP-NN.
 */
#include "dw_conv.h"
#include <string.h>
#include <esp_nn.h>
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

namespace {

using namespace tflite;

struct OpData {
    OpDataConv conv;
    int scratch_idx;               /* workspace ESP-NN, -1 = khong can */
    int sub_in_idx, sub_out_idx;   /* luoi con khi tach pha, -1 = khong tach */
};

int ceil_div(int a, int b) { return a <= 0 ? 0 : (a + b - 1) / b; }

bool phased(const TfLiteDepthwiseConvParams &p, const OpDataConv &c)
{
    int dh = p.dilation_height_factor, dw = p.dilation_width_factor;
    return (dh > 1 || dw > 1) && p.stride_height == 1 && p.stride_width == 1 &&
           c.padding.height % dh == 0 && c.padding.width % dw == 0;
}

/* Bai toan ESP-NN: ca anh (pha 0 khi khong tach) hoac luoi con pha (py, px) */
struct Problem {
    data_dims_t in, filter, out;
    dw_conv_params_t p;
};

Problem problem(const TfLiteDepthwiseConvParams &params, const OpDataConv &c, const int *in_hwc,
                const int *f_hwc, const int *out_hwc, int py, int px)
{
    int dh = 1, dw = 1;
    if (phased(params, c)) { dh = params.dilation_height_factor; dw = params.dilation_width_factor; }
    Problem pr;
    pr.in = {.width = ceil_div(in_hwc[1] - px, dw), .height = ceil_div(in_hwc[0] - py, dh),
             .channels = in_hwc[2], .extra = 1};
    pr.out = {.width = ceil_div(out_hwc[1] - px, dw), .height = ceil_div(out_hwc[0] - py, dh),
              .channels = out_hwc[2], .extra = 1};
    pr.filter = {.width = f_hwc[1], .height = f_hwc[0], .channels = f_hwc[2], .extra = 0};
    pr.p = {.in_offset = -c.input_zero_point, .out_offset = c.output_zero_point,
            .ch_mult = params.depth_multiplier,
            .stride = {.width = params.stride_width, .height = params.stride_height},
            .padding = {.width = (c.padding.width / dw), .height = (c.padding.height / dh)},
            .dilation = {.width = 0, .height = 0},
            .activation = {.min = c.output_activation_min, .max = c.output_activation_max}};
    return pr;
}

void *Init(TfLiteContext *ctx, const char *, size_t)
{
    return ctx->AllocatePersistentBuffer(ctx, sizeof(OpData));
}

TfLiteStatus Prepare(TfLiteContext *ctx, TfLiteNode *node)
{
    auto *d = static_cast<OpData *>(node->user_data);
    const auto &params = *static_cast<const TfLiteDepthwiseConvParams *>(node->builtin_data);
    MicroContext *mc = GetMicroContext(ctx);
    TfLiteTensor *in = mc->AllocateTempInputTensor(node, kDepthwiseConvInputTensor);
    TfLiteTensor *filter = mc->AllocateTempInputTensor(node, kDepthwiseConvWeightsTensor);
    TfLiteTensor *out = mc->AllocateTempOutputTensor(node, kDepthwiseConvOutputTensor);
    TF_LITE_ENSURE(ctx, in && filter && out);
    TF_LITE_ENSURE_MSG(ctx, in->type == kTfLiteInt8 && filter->type == kTfLiteInt8 && out->type == kTfLiteInt8,
                       "DEPTHWISE_CONV_2D: firmware chi ho tro int8");
    TF_LITE_ENSURE_EQ(ctx, in->dims->size, 4);
    TF_LITE_ENSURE_EQ(ctx, filter->dims->size, 4);
    TF_LITE_ENSURE_EQ(ctx, out->dims->size, 4);
    TF_LITE_ENSURE_EQ(ctx, filter->dims->data[0], 1);
    TF_LITE_ENSURE(ctx, params.depth_multiplier > 0 && params.dilation_height_factor > 0 &&
                        params.dilation_width_factor > 0);
    TF_LITE_ENSURE_EQ(ctx, filter->dims->data[3], in->dims->data[3] * params.depth_multiplier);
    TF_LITE_ENSURE_EQ(ctx, out->dims->data[3], filter->dims->data[3]);
    TF_LITE_ENSURE_EQ(ctx, in->dims->data[0], out->dims->data[0]);

    const int in_hwc[3] = {in->dims->data[1], in->dims->data[2], in->dims->data[3]};
    const int f_hwc[3] = {filter->dims->data[1], filter->dims->data[2], filter->dims->data[3]};
    const int out_hwc[3] = {out->dims->data[1], out->dims->data[2], out->dims->data[3]};
    d->conv.per_channel_output_multiplier =
        static_cast<int32_t *>(ctx->AllocatePersistentBuffer(ctx, f_hwc[2] * sizeof(int32_t)));
    d->conv.per_channel_output_shift =
        static_cast<int32_t *>(ctx->AllocatePersistentBuffer(ctx, f_hwc[2] * sizeof(int32_t)));
    TF_LITE_ENSURE_STATUS(CalculateOpDataDepthwiseConv(ctx, node, params, in_hwc[1], in_hwc[0], f_hwc[1], f_hwc[0],
                                                       out_hwc[1], out_hwc[0], in->type, &d->conv));

    /* pha (0, 0) la luoi con lon nhat -> du cho moi pha */
    Problem pr = problem(params, d->conv, in_hwc, f_hwc, out_hwc, 0, 0);
    d->sub_in_idx = d->sub_out_idx = -1;
    if (phased(params, d->conv)) {
        TF_LITE_ENSURE_STATUS(ctx->RequestScratchBufferInArena(
            ctx, pr.in.width * pr.in.height * pr.in.channels, &d->sub_in_idx));
        TF_LITE_ENSURE_STATUS(ctx->RequestScratchBufferInArena(
            ctx, pr.out.width * pr.out.height * pr.out.channels, &d->sub_out_idx));
    }
    int scratch = esp_nn_get_depthwise_conv_scratch_size(&pr.in, &pr.filter, &pr.out, &pr.p);
    d->scratch_idx = -1;
    if (scratch > 0) TF_LITE_ENSURE_STATUS(ctx->RequestScratchBufferInArena(ctx, scratch, &d->scratch_idx));

    mc->DeallocateTempTfLiteTensor(in);
    mc->DeallocateTempTfLiteTensor(filter);
    mc->DeallocateTempTfLiteTensor(out);
    return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext *ctx, TfLiteNode *node)
{
    const auto &params = *static_cast<const TfLiteDepthwiseConvParams *>(node->builtin_data);
    const OpData &d = *static_cast<const OpData *>(node->user_data);
    const TfLiteEvalTensor *in = micro::GetEvalInput(ctx, node, kDepthwiseConvInputTensor);
    const TfLiteEvalTensor *filter = micro::GetEvalInput(ctx, node, kDepthwiseConvWeightsTensor);
    const TfLiteEvalTensor *bias =
        NumInputs(node) == 3 ? micro::GetEvalInput(ctx, node, kDepthwiseConvBiasTensor) : nullptr;
    TfLiteEvalTensor *out = micro::GetEvalOutput(ctx, node, kDepthwiseConvOutputTensor);

    const int in_hwc[3] = {in->dims->data[1], in->dims->data[2], in->dims->data[3]};
    const int f_hwc[3] = {filter->dims->data[1], filter->dims->data[2], filter->dims->data[3]};
    const int out_hwc[3] = {out->dims->data[1], out->dims->data[2], out->dims->data[3]};
    const int8_t *x = micro::GetTensorData<int8_t>(in);
    const int8_t *w = micro::GetTensorData<int8_t>(filter);
    const int32_t *b = micro::GetOptionalTensorData<int32_t>(bias);
    int8_t *y = micro::GetTensorData<int8_t>(out);
    const int batches = in->dims->data[0];
    const int in_size = in_hwc[0] * in_hwc[1] * in_hwc[2], out_size = out_hwc[0] * out_hwc[1] * out_hwc[2];
    const quant_data_t q = {.shift = d.conv.per_channel_output_shift, .mult = d.conv.per_channel_output_multiplier};

    const bool dilated = params.dilation_height_factor > 1 || params.dilation_width_factor > 1;
    if (dilated && d.sub_in_idx < 0) {   /* stride/pad khong tach pha duoc: reference nhu kernel goc */
        micro::reference_integer_ops::DepthwiseConvPerChannel(
            DepthwiseConvParamsQuantized(params, d.conv), d.conv.per_channel_output_multiplier,
            d.conv.per_channel_output_shift, micro::GetTensorShape(in), x, micro::GetTensorShape(filter), w,
            micro::GetTensorShape(bias), b, micro::GetTensorShape(out), y);
        return kTfLiteOk;
    }
    esp_nn_set_depthwise_conv_scratch_buf(d.scratch_idx >= 0 ? ctx->GetScratchBuffer(ctx, d.scratch_idx) : nullptr);
    if (!dilated) {
        Problem pr = problem(params, d.conv, in_hwc, f_hwc, out_hwc, 0, 0);
        for (int n = 0; n < batches; n++)
            esp_nn_depthwise_conv_s8(&pr.in, x + n * in_size, &pr.filter, w, b, &pr.out, y + n * out_size, &pr.p, &q);
        return kTfLiteOk;
    }

    const int dh = params.dilation_height_factor, dw = params.dilation_width_factor;
    const int cin = in_hwc[2], cout = out_hwc[2];
    auto *sub_in = static_cast<int8_t *>(ctx->GetScratchBuffer(ctx, d.sub_in_idx));
    auto *sub_out = static_cast<int8_t *>(ctx->GetScratchBuffer(ctx, d.sub_out_idx));
    for (int n = 0; n < batches; n++) {
        const int8_t *xn = x + n * in_size;
        int8_t *yn = y + n * out_size;
        for (int py = 0; py < dh; py++)
            for (int px = 0; px < dw; px++) {
                Problem pr = problem(params, d.conv, in_hwc, f_hwc, out_hwc, py, px);
                if (!pr.out.width || !pr.out.height) continue;
                for (int Y = 0; Y < pr.in.height; Y++)
                    for (int X = 0; X < pr.in.width; X++)
                        memcpy(sub_in + (Y * pr.in.width + X) * cin,
                               xn + ((dh * Y + py) * in_hwc[1] + dw * X + px) * cin, cin);
                esp_nn_depthwise_conv_s8(&pr.in, sub_in, &pr.filter, w, b, &pr.out, sub_out, &pr.p, &q);
                for (int Y = 0; Y < pr.out.height; Y++)
                    for (int X = 0; X < pr.out.width; X++)
                        memcpy(yn + ((dh * Y + py) * out_hwc[1] + dw * X + px) * cout,
                               sub_out + (Y * pr.out.width + X) * cout, cout);
            }
    }
    return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_DEPTHWISE_CONV_2D_ESPNN_DILATED()
{
    return tflite::micro::RegisterOp(Init, Prepare, Eval);
}
