/* Logic thuan C (khong phu thuoc IDF) -> test duoc tren may host: test/test_logic.c */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NUM_CLASSES 7   /* thu tu = classes.txt cua dataset */
#define NUM_INTENTS 5   /* sorted(df.intent.unique()) trong baseline.ipynb */
#define SEQ_LEN     32

extern const char *const CLASS_NAMES[NUM_CLASSES];
extern const char *const INTENT_NAMES[NUM_INTENTS];

typedef struct { int cls; float score, x1, y1, x2, y2; } det_t;   /* toa do chuan hoa 0..1 */

/* Hau xu ly = checkpoints/<model>/config.json, giong decode() trong tools/infer_pc.py */
typedef struct {
    float conf;           /* bo box co score < conf */
    float nms_iou;        /* NMS theo tung class: bo box co IoU > nms_iou voi box diem cao hon */
    float center_scale;   /* tam = (sigmoid(t) * center_scale + center_bias + o) / kich thuoc luoi */
    float center_bias;
    int topk;             /* so class (logit cao nhat) lay o moi o, 1..NUM_CLASSES */
} decode_cfg_t;

/* g: output da dequantize, layout NHWC [H][W][5+NUM_CLASSES] = obj, tx, ty, w, h, cls logits.
 * cand: bo nho tam >= H*W*topk phan tu (giu moi ung vien truoc NMS).
 * Ghi toi da max box vao out, sap theo score giam dan; tra ve so box. */
int decode_grid(const float *g, int H, int W, const decode_cfg_t *cfg, det_t *cand, det_t *out, int max);

/* lowercase, ky tu khong phai [a-z0-9_] -> ' ' (giong re.findall(r"\w+") tren chuoi khong dau) */
void normalize_text(char *s);

/* vocab[k] co id k+2; 0 = pad, 1 = unknown */
void tokenize(const char *norm, const char *const *vocab, int nv, int32_t ids[SEQ_LEN]);

void make_answer(int intent, const char *norm_q, const det_t *d, int n, char *out, size_t sz);

#ifdef __cplusplus
}
#endif
