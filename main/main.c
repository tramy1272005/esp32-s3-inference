/*
 * Web server inference tren ESP32-S3:
 *   GET  /     trang web (tai anh, nhap cau hoi, Run)
 *   POST /run  body = 320x240 RGB888 (230400 byte, trinh duyet da resize) + cau hoi (ASCII, da bo dau)
 *              -> JSON {ms_det, ms_intent, det, img, dets:[{c,s,b:[x1,y1,x2,y2]}], intent, answer}
 *   POST /run?img=<so>  body = chi cau hoi: hoi tiep tren anh da gui (so "img" cua phan hoi truoc)
 *   GET  :81/stream  MJPEG camera OV7670 (neu co) - chua noi vao detect/intent
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "nvs_flash.h"
#include "infer.h"
#include "cam.h"
#include "model_config.h"

#define MAX_Q 512
#define RECV_TIMEOUTS 4   /* so lan recv timeout (5 s/lan) lien tiep truoc khi bo request */

static const char *TAG = "main";
static EventGroupHandle_t s_ev;
#define BIT_GOT_IP BIT0
#define BIT_FAIL   BIT1
static int s_retry;
static bool s_ap_mode, s_connected_once;

static void on_wifi(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_ap_mode) return;
        if (s_connected_once || s_retry < CONFIG_WIFI_MAX_RETRY) {
            s_retry++;
            ESP_LOGW(TAG, "Mat ket noi WiFi, thu lai (%d)", s_retry);
            esp_wifi_connect();
        } else {
            xEventGroupSetBits(s_ev, BIT_FAIL);
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        s_retry = 0;
        s_connected_once = true;
        ESP_LOGI(TAG, "==> Mo trinh duyet: http://" IPSTR "/", IP2STR(&e->ip_info.ip));
        xEventGroupSetBits(s_ev, BIT_GOT_IP);
    }
}

/* SSID toi da 32 byte, khong can ket thuc bang 0 -> copy theo do dai (strlcpy chi giu 31 ky tu) */
static size_t copy_ssid(uint8_t dst[32], const char *src)
{
    size_t n = strnlen(src, 32);
    memcpy(dst, src, n);
    return n;
}

static void start_softap(void)
{
    s_ap_mode = true;
    esp_wifi_stop();
    wifi_config_t ap = {0};
    ap.ap.ssid_len = copy_ssid(ap.ap.ssid, CONFIG_AP_SSID);
    bool secure = strlen(CONFIG_AP_PASSWORD) >= 8;
    if (secure) strlcpy((char *)ap.ap.password, CONFIG_AP_PASSWORD, sizeof(ap.ap.password));
    else if (strlen(CONFIG_AP_PASSWORD) > 0) ESP_LOGE(TAG, "Mat khau AP < 8 ky tu (WPA2 khong chap nhan) -> AP MO");
    ap.ap.channel = 6;
    ap.ap.max_connection = 4;
    ap.ap.authmode = secure ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_LOGW(TAG, "==> Che do AP: ket noi WiFi \"%s\" (%s%s%s) roi mo http://192.168.4.1/", CONFIG_AP_SSID,
             secure ? "pass \"" : "KHONG mat khau", secure ? CONFIG_AP_PASSWORD : "", secure ? "\"" : "");
}

static void wifi_start(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    s_ev = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_wifi, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_wifi, NULL));

    if (strlen(CONFIG_WIFI_SSID) == 0) {
        start_softap();
    } else {
        wifi_config_t sta = {0};
        copy_ssid(sta.sta.ssid, CONFIG_WIFI_SSID);
        strlcpy((char *)sta.sta.password, CONFIG_WIFI_PASSWORD, sizeof(sta.sta.password));
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
        ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta));
        ESP_ERROR_CHECK(esp_wifi_start());
        ESP_LOGI(TAG, "Dang ket noi WiFi \"%s\"...", CONFIG_WIFI_SSID);
        EventBits_t b = xEventGroupWaitBits(s_ev, BIT_GOT_IP | BIT_FAIL, pdFALSE, pdFALSE,
                                            pdMS_TO_TICKS(20000));
        if (!(b & BIT_GOT_IP)) {
            ESP_LOGW(TAG, "Khong ket noi duoc WiFi -> chuyen sang AP du phong");
            start_softap();
        }
    }
    esp_wifi_set_ps(WIFI_PS_NONE);
}

extern const char index_html[] asm("_binary_index_html_start");
extern const char index_html_end[] asm("_binary_index_html_end");
static uint8_t *s_body;   /* PSRAM: [anh] + cau hoi cua request dang xu ly */

/* Anh gan nhat ESP nhan va box cua anh do. Model tat dinh: cung anh -> dung lai box, giong het chay lai.
 * s_img_seq tang moi khi co anh moi (0 = chua co anh); trang web gui lai ?img=<so> khi chi gui cau hoi. */
static uint8_t *s_img;
static uint32_t s_img_seq;
static bool s_det_ok;
static det_t s_det[MAX_DETS];
static int s_ndet;

static esp_err_t index_get(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, index_html, index_html_end - index_html);
}

static esp_err_t run_request(httpd_req_t *req)
{
    size_t len = req->content_len;
    size_t img = len >= IMG_BYTES ? IMG_BYTES : 0;   /* body ngan hon 1 anh = chi co cau hoi */
    if (len - img > MAX_Q)
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "body = [230400 byte RGB] + cau hoi <= 512 byte");
    for (size_t got = 0, timeouts = 0; got < len;) {
        int r = httpd_req_recv(req, (char *)s_body + got, len - got);
        if (r == HTTPD_SOCK_ERR_TIMEOUT && ++timeouts < RECV_TIMEOUTS) continue;
        if (r <= 0) return ESP_FAIL;   /* client mat ket noi/treo -> giai phong task httpd duy nhat */
        got += r;
        timeouts = 0;
    }
    char *q = (char *)s_body + img;
    q[len - img] = 0;
    normalize_text(q);

    if (img) {
        if (!s_img_seq || memcmp(s_body, s_img, IMG_BYTES) != 0) {   /* anh moi -> phai chay detection */
            memcpy(s_img, s_body, IMG_BYTES);
            s_img_seq++;
            s_det_ok = false;
        }
    } else {
        char qs[32], v[12];
        unsigned long want = 0;
        if (httpd_req_get_url_query_str(req, qs, sizeof qs) == ESP_OK &&
            httpd_query_key_value(qs, "img", v, sizeof v) == ESP_OK)
            want = strtoul(v, NULL, 10);
        if (!s_img_seq || want != s_img_seq)   /* ESP vua khoi dong lai / client khac da gui anh khac */
            return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "ESP khong con anh nay, gui kem anh");
    }

    int64_t t0 = esp_timer_get_time();
    int intent = strspn(q, " ") < strlen(q) ? infer_intent(q) : -1;
    int64_t t1 = esp_timer_get_time();
    /* OUT_OF_SCOPE: dap an khong dung box -> khong can detection; dap an van giong het */
    bool oos = intent >= 0 && !strcmp(INTENT_NAMES[intent], "OUT_OF_SCOPE");
    const char *det = s_det_ok ? "cache" : oos ? "skip" : "run";
    if (!s_det_ok && !oos) {
        int n = infer_detect(s_img, s_det, MAX_DETS);
        if (n < 0) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "detection loi");
        s_ndet = n;
        s_det_ok = true;
    }
    int64_t t2 = esp_timer_get_time();
    int n = s_det_ok ? s_ndet : 0;
    char answer[256] = "";
    if (intent >= 0) make_answer(intent, q, s_det, n, answer, sizeof answer);

    static char js[MAX_DETS * 80 + 512];
    size_t p = snprintf(js, sizeof js, "{\"ms_det\":%d,\"ms_intent\":%d,\"det\":\"%s\",\"img\":%u,\"dets\":[",
                        (int)((t2 - t1) / 1000), (int)((t1 - t0) / 1000), det, (unsigned)s_img_seq);
    for (int i = 0; i < n; i++)
        p += snprintf(js + p, sizeof js - p, "%s{\"c\":\"%s\",\"s\":%.3f,\"b\":[%.4f,%.4f,%.4f,%.4f]}",
                      i ? "," : "", CLASS_NAMES[s_det[i].cls], s_det[i].score,
                      s_det[i].x1, s_det[i].y1, s_det[i].x2, s_det[i].y2);
    snprintf(js + p, sizeof js - p, "],\"intent\":\"%s\",\"answer\":\"%s\"}",
             intent >= 0 ? INTENT_NAMES[intent] : "", answer);   /* answer khong chua dau " */
    ESP_LOGI(TAG, "%d box (%s), det %d ms, intent %s", n, det, (int)((t2 - t1) / 1000),
             intent >= 0 ? INTENT_NAMES[intent] : "-");
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, js);
}

static esp_err_t run_post(httpd_req_t *req)
{
    camera_stream_pause(true);   /* tu luc nhan anh: stream MJPEG chiem Wi-Fi va CPU, lam tai anh len cham */
    esp_err_t res = run_request(req);
    camera_stream_pause(false);
    return res;
}

void app_main(void)
{
    s_body = heap_caps_malloc(IMG_BYTES + MAX_Q + 1, MALLOC_CAP_SPIRAM);
    s_img = heap_caps_malloc(IMG_BYTES, MALLOC_CAP_SPIRAM);
    ESP_ERROR_CHECK(s_body && s_img ? ESP_OK : ESP_ERR_NO_MEM);
    if (infer_init() != 0) ESP_LOGE(TAG, "Nap model loi -> /run se khong dung duoc");
    wifi_start();

    httpd_handle_t h;
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 16 * 1024;   /* Invoke() chay trong task httpd */
    cfg.core_id = 0;              /* cung core voi infer_init -> worker ESP-NN o core 1 (infer.cc) */
    ESP_ERROR_CHECK(httpd_start(&h, &cfg));
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/", .method = HTTP_GET, .handler = index_get});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/run", .method = HTTP_POST, .handler = run_post});

    if (camera_web_start() != ESP_OK) ESP_LOGW(TAG, "Khong co camera -> web chi dung anh tai len");
}
