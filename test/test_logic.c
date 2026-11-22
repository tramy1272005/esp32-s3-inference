/* xem README */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "logic.h"

#define C (5 + NUM_CLASSES)

static const decode_cfg_t BASELINE = {0.3f, 0.5f, 1.0f, 0.0f, 1};
static const decode_cfg_t V13 = {0.3f, 0.6f, 2.0f, -0.5f, 2};

static void clear(float *g, int H, int W)
{
    memset(g, 0, sizeof(float) * H * W * C);
    for (int i = 0; i < H * W; i++) g[i * C] = -10;   /* obj ~ 0 */
}

static void put(float *g, int W, int y, int x, int cls, float obj)
{
    float *v = g + (y * W + x) * C;
    v[0] = obj; v[1] = v[2] = 0; v[3] = v[4] = 0;    /* offset sig(0)=0.5, w=h=0.5 */
    for (int k = 0; k < NUM_CLASSES; k++) v[5 + k] = 0;
    v[5 + cls] = 10;
}

static void test_baseline_and_answers(void)
{
    enum { H = 15, W = 20 };
    static float g[H * W * C];
    static det_t cand[H * W];
    clear(g, H, W);
    put(g, W, 7, 2, 1, 5);          /* cup ben trai */
    put(g, W, 7, 3, 1, 4);          /* cup chong len cai tren -> NMS bo */
    put(g, W, 7, 17, 1, 5);         /* cup ben phai */
    put(g, W, 2, 10, 3, 5);         /* book giua */
    det_t d[64];
    int n = decode_grid(g, H, W, &BASELINE, cand, d, 64);
    assert(n == 3);
    assert(d[0].score >= d[1].score && d[1].score >= d[2].score);
    assert(d[0].cls == 3 && fabsf((d[0].x1 + d[0].x2) / 2 - 10.5f / W) < 1e-6f);   /* (sig(0) + x) / W */

    const char *vocab[] = {"bao", "co", "coc", "nhieu"};
    char q[] = "Co bao nhieu COC xyz?";   /* web da bo dau truoc khi gui */
    normalize_text(q);
    int32_t ids[SEQ_LEN];
    tokenize(q, vocab, 4, ids);
    assert(ids[0] == 3 && ids[1] == 2 && ids[2] == 5 && ids[3] == 4 && ids[4] == 1 && ids[5] == 0);

    char a[256];
    char q1[] = "co bao nhieu coc"; make_answer(0, q1, d, n, a, sizeof a); puts(a); assert(strstr(a, "2"));
    char q2[] = "co dien thoai khong"; make_answer(1, q2, d, n, a, sizeof a); puts(a); assert(strstr(a, "Không"));
    char q3[] = "sach nam o dau"; make_answer(3, q3, d, n, a, sizeof a); puts(a); assert(strstr(a, "giữa"));
    make_answer(2, q1, d, n, a, sizeof a); puts(a); assert(!strcmp(a, "Có 2 loại đối tượng: cốc, sách."));
    make_answer(4, q1, d, n, a, sizeof a); puts(a);
    char q4[] = "hop co khong phu"; make_answer(1, q4, d, 0, a, sizeof a); puts(a);
}

static void test_v13_decode(void)
{
    enum { H = 30, W = 40 };
    static float g[H * W * C];
    static det_t cand[H * W * 2];
    det_t d[100];

    /* tam = (2*sig(t) - 0.5 + x) / W; top-2 class: o mo ho cup/bottle cho ca hai box */
    clear(g, H, W);
    float *v = g + (5 * W + 8) * C;
    v[0] = 6; v[1] = v[2] = 0; v[3] = v[4] = -1;
    v[5 + 1] = 2; v[5 + 0] = 2 - logf(1.5f);    /* p(cup)=0.6, p(bottle)=0.4 (bo qua 5 class con lai) */
    for (int k = 2; k < NUM_CLASSES; k++) v[5 + k] = -20;
    int n = decode_grid(g, H, W, &V13, cand, d, 100);
    assert(n == 2 && d[0].cls == 1 && d[1].cls == 0);
    assert(fabsf((d[0].x1 + d[0].x2) / 2 - 8.5f / W) < 1e-6f && fabsf((d[0].y1 + d[0].y2) / 2 - 5.5f / H) < 1e-6f);
    assert(fabsf(d[1].score / d[0].score - 0.4f / 0.6f) < 1e-4f);

    /* nhieu ung vien hon max: box manh nhat nam o hang cuoi van phai duoc giu (khong cat truoc NMS) */
    clear(g, H, W);
    for (int y = 0; y < H - 1; y++)
        for (int x = 0; x < W; x += 3) {
            put(g, W, y, x, 3, 2);
            g[(y * W + x) * C + 3] = g[(y * W + x) * C + 4] = -6;   /* box nho -> khong chong nhau */
        }
    put(g, W, H - 1, 20, 6, 8);
    n = decode_grid(g, H, W, &V13, cand, d, 100);
    assert(n == 100 && d[0].cls == 6);

    /* score bang nhau: giu o xuat hien truoc (nhu sorted() on dinh cua Python) */
    clear(g, H, W);
    put(g, W, 10, 10, 4, 5);
    put(g, W, 10, 11, 4, 5);                  /* chong len, cung score */
    n = decode_grid(g, H, W, &V13, cand, d, 100);
    assert(n == 1 && fabsf((d[0].x1 + d[0].x2) / 2 - 10.5f / W) < 1e-6f);
}

int main(void)
{
    test_baseline_and_answers();
    test_v13_decode();
    puts("OK");
    return 0;
}
