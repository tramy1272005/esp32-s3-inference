# cmake -P: chep nguyen byte file IN (.tflite) thanh mang NAME[] + NAME_len trong file assembly OUT.
# Khac target_add_binary_data cua IDF: can hang 16 byte (TFLM/ESP-NN doc trong so bang lenh SIMD 128 bit).
file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" len)
math(EXPR len "${len} / 2")
string(REGEX REPLACE "................................" ".byte \\0\n" hex "${hex}")   # 16 byte / dong
string(REGEX REPLACE "[^\n]+$" ".byte \\0\n" hex "${hex}")
string(REGEX REPLACE "[0-9a-f][0-9a-f]" "0x\\0," hex "${hex}")
string(REGEX REPLACE ",\n" "\n" hex "${hex}")
file(WRITE "${OUT}" "/* Sinh tu ${IN} */\n.section .rodata.${NAME}\n.balign 16\n.global ${NAME}\n${NAME}:\n${hex}"
                    ".balign 4\n.global ${NAME}_len\n${NAME}_len:\n.word ${len}\n")
