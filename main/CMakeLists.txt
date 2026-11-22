# Bo model chon trong menuconfig: ESP32-S3 Infer -> Bo model. Firmware lay truc tiep tu checkpoints/<model>/:
#   det_int8.tflite, textcnn_int8.tflite -> mang C can hang 16 byte (embed_aligned.cmake)
#   vocab.cc/.h                          -> bien dich thang
#   config.json                          -> hau xu ly (MODEL_*), cung file tools/infer_pc.py doc
if(CONFIG_INFER_MODEL_BASELINE)
    set(model baseline)
else()
    set(model v13)
endif()
set(ckpt ${CMAKE_CURRENT_LIST_DIR}/../checkpoints/${model})
foreach(f det_int8.tflite textcnn_int8.tflite vocab.cc vocab.h config.json)
    if(NOT EXISTS ${ckpt}/${f})
        message(FATAL_ERROR "Thieu checkpoints/${model}/${f} - chay python tools/verify_models.py")
    endif()
endforeach()

idf_component_register(
    SRCS "main.c" "logic.c" "infer.cc" "dw_conv.cc" "cam.c" ${ckpt}/vocab.cc
    INCLUDE_DIRS "."
    PRIV_INCLUDE_DIRS ${ckpt}
    EMBED_FILES "index.html"
    REQUIRES esp_wifi esp_netif esp_event nvs_flash esp_http_server esp_timer
)

foreach(pair "det_int8.tflite:det_model" "textcnn_int8.tflite:textcnn_model")
    string(REPLACE ":" ";" pair ${pair})
    list(GET pair 0 file)
    list(GET pair 1 symbol)
    set(out ${CMAKE_CURRENT_BINARY_DIR}/${symbol}_${model}.S)
    add_custom_command(OUTPUT ${out}
        COMMAND ${CMAKE_COMMAND} -D IN=${ckpt}/${file} -D OUT=${out} -D NAME=${symbol}
                -P ${CMAKE_CURRENT_LIST_DIR}/embed_aligned.cmake
        MAIN_DEPENDENCY ${ckpt}/${file}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/embed_aligned.cmake
        VERBATIM)
    target_sources(${COMPONENT_LIB} PRIVATE ${out})
endforeach()

file(READ ${ckpt}/config.json cfg)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${ckpt}/config.json)
set(defs "MODEL_NAME=\"${model}\"")
foreach(key conf_threshold nms_iou center_scale center_bias topk_classes max_detections)
    string(JSON value GET "${cfg}" ${key})
    string(TOUPPER ${key} name)
    list(APPEND defs "MODEL_${name}=${value}")
endforeach()
target_compile_definitions(${COMPONENT_LIB} PRIVATE ${defs})
