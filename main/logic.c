#include "logic.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const CLASS_NAMES[NUM_CLASSES] = {"bottle", "cup", "phone", "book", "mouse", "box", "toy_car"};
const char *const INTENT_NAMES[NUM_INTENTS] = {"COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"};

static const char *const VN[NUM_CLASSES] = {"chai", "cốc", "điện thoại", "sách", "chuột", "hộp", "xe đồ chơi"};
/* tu khoa (khong dau) de biet cau hoi nhac toi class nao */
static const char *const KW[NUM_CLASSES][4] = {
    {"chai"}, {"coc", "tach", "ly"}, {"thoai", "smartphone"}, {"sach"},
    {"chuot"}, {"hop", "thung"}, {"xe", "oto"},
};

static float sig(float x) { return 1.f / (1.f + expf(-x)); }
static float clamp01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

static float box_iou(const det_t *a, const det_t *b)
{
    float w = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1);
    float h = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
    if (w <= 0 || h <= 0) return 0;
    float inter = w * h;
    float u = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
    return u > 0 ? inter / u : 0;
}

/* Cac class theo logit giam dan; bang nhau -> index nho truoc (nhu np.argsort(-v, kind="stable")) */
static void top_classes(const float *logit, int k, int *order)
{
    int used[NUM_CLASSES] = {0};
    for (int r = 0; r < k; r++) {
        int best = -1;
        for (int c = 0; c < NUM_CLASSES; c++)
            if (!used[c] && (best < 0 || logit[c] > logit[best])) best = c;
        used[best] = 1;
        order[r] = best;
    }
}

/* = decode + softmax + NMS theo class trong tools/infer_pc.py (cung thu tu phep tinh float32) */
int decode_grid(const float *g, int H, int W, const decode_cfg_t *cfg, det_t *cand, det_t *out, int max)
{
    const int C = 5 + NUM_CLASSES;
    const int topk = cfg->topk < 1 ? 1 : cfg->topk > NUM_CLASSES ? NUM_CLASSES : cfg->topk;
    int n = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const float *v = g + (y * W + x) * C, *logit = v + 5;
            float obj = sig(v[0]);
            if (obj < cfg->conf) continue;   /* score = obj * p <= obj: bo som, ket qua khong doi */
            int order[NUM_CLASSES];
            top_classes(logit, topk, order);
            float sum = 0;
            for (int k = 0; k < NUM_CLASSES; k++) sum += expf(logit[k] - logit[order[0]]);
            float cx = (sig(v[1]) * cfg->center_scale + cfg->center_bias + x) / W;
            float cy = (sig(v[2]) * cfg->center_scale + cfg->center_bias + y) / H;
            float w = sig(v[3]), h = sig(v[4]);
            for (int r = 0; r < topk; r++) {
                float score = topk == 1 ? obj / sum : obj * (expf(logit[order[r]] - logit[order[0]]) / sum);
                if (score < cfg->conf) continue;
                cand[n++] = (det_t){order[r], score, clamp01(cx - w / 2), clamp01(cy - h / 2),
                                    clamp01(cx + w / 2), clamp01(cy + h / 2)};
            }
        }
    /* sap xep on dinh (nhu sorted() cua Python): score bang nhau giu thu tu o -> ESP va PC chon cung box.
     * Insertion sort: so ung vien vuot nguong thuc te chi vai chuc */
    for (int i = 1; i < n; i++) {
        det_t t = cand[i];
        int j = i;
        for (; j > 0 && cand[j - 1].score < t.score; j--) cand[j] = cand[j - 1];
        cand[j] = t;
    }
    int keep = 0;
    for (int i = 0; i < n && keep < max; i++) {
        int ok = 1;
        for (int j = 0; j < keep && ok; j++)
            if (out[j].cls == cand[i].cls && box_iou(&out[j], &cand[i]) > cfg->nms_iou) ok = 0;
        if (ok) out[keep++] = cand[i];
    }
    return keep;
}

void normalize_text(char *s)
{
    for (; *s; s++) {
        char c = *s;
        if (c >= 'A' && c <= 'Z') *s = c - 'A' + 'a';
        else if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) *s = ' ';
    }
}

void tokenize(const char *norm, const char *const *vocab, int nv, int32_t ids[SEQ_LEN])
{
    int n = 0;
    memset(ids, 0, SEQ_LEN * sizeof(int32_t));
    while (*norm && n < SEQ_LEN) {
        while (*norm == ' ') norm++;
        size_t len = strcspn(norm, " ");
        if (!len) break;
        int id = 1;
        for (int k = 0; k < nv; k++)
            if (strlen(vocab[k]) == len && !memcmp(vocab[k], norm, len)) { id = k + 2; break; }
        ids[n++] = id;
        norm += len;
    }
}

static int has_word(const char *norm, const char *w)
{
    size_t len = strlen(w);
    for (const char *p = norm; (p = strstr(p, w)); p++)
        if ((p == norm || p[-1] == ' ') && (p[len] == ' ' || p[len] == 0)) return 1;
    return 0;
}

static int find_class(const char *norm)
{
    for (int c = 0; c < NUM_CLASSES; c++)
        for (int k = 0; k < 4 && KW[c][k]; k++)
            if (has_word(norm, KW[c][k])) return c;
    return -1;
}

void make_answer(int intent, const char *norm_q, const det_t *d, int n, char *out, size_t sz)
{
    const char *name = INTENT_NAMES[intent];
    if (!strcmp(name, "OUT_OF_SCOPE")) {
        snprintf(out, sz, "Câu hỏi nằm ngoài phạm vi.");
        return;
    }
    if (!strcmp(name, "LIST")) {
        int seen[NUM_CLASSES] = {0}, k = 0;
        for (int i = 0; i < n; i++) k += !seen[d[i].cls]++;
        size_t p = snprintf(out, sz, "Có %d loại đối tượng", k);
        const char *sep = ":";
        for (int c = 0; c < NUM_CLASSES && p < sz; c++)
            if (seen[c]) { p += snprintf(out + p, sz - p, "%s %s", sep, VN[c]); sep = ","; }
        if (p < sz) snprintf(out + p, sz - p, ".");
        return;
    }
    int c = find_class(norm_q);
    if (c < 0) {
        snprintf(out, sz, "Không xác định được đối tượng trong câu hỏi.");
        return;
    }
    int cnt = 0, best = -1;
    for (int i = 0; i < n; i++)
        if (d[i].cls == c) { cnt++; if (best < 0) best = i; }   /* d da sort theo score */
    if (!strcmp(name, "COUNT")) {
        snprintf(out, sz, "Có %d %s.", cnt, VN[c]);
    } else if (!strcmp(name, "EXIST")) {
        snprintf(out, sz, cnt ? "Có %s trong ảnh." : "Không có %s trong ảnh.", VN[c]);
    } else if (best < 0) {
        snprintf(out, sz, "Không thấy %s trong ảnh.", VN[c]);
    } else {
        float cx = (d[best].x1 + d[best].x2) / 2;
        snprintf(out, sz, "%s nằm %s.", VN[c], cx < 1.f / 3 ? "bên trái" : cx < 2.f / 3 ? "ở giữa" : "bên phải");
    }
}
