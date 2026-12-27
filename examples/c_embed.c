/* Minimal C embedding example for Neural Systems Runtime C ABI (`ns_ffi.dll` / `libns_ffi.so`).
 *
 * Build on Windows (MinGW / GCC):
 *   gcc -Iinclude examples/c_embed.c -Llib -lns_ffi -o c_embed.exe
 * Build on Windows (MSVC Developer Prompt):
 *   cl /Iinclude examples\c_embed.c lib\ns_ffi.dll.lib /Fe:c_embed.exe
 */

#include <stdio.h>
#include <stdlib.h>
#include "neural_systems.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_path> [prompt]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* prompt = (argc >= 3) ? argv[2] : "Explain ownership in Rust.";

    printf("Neural Systems Runtime C ABI version: %s\n", ns_version());

    NsModel* model = NULL;
    if (ns_model_load(model_path, NULL, 0, &model) != NS_OK) {
        fprintf(stderr, "ns_model_load failed: %s\n", ns_last_error());
        return 2;
    }

    NsSession* session = NULL;
    if (ns_session_create(model, &session) != NS_OK) {
        fprintf(stderr, "ns_session_create failed: %s\n", ns_last_error());
        ns_model_free(model);
        return 3;
    }

    char out_buf[4096];
    size_t written = 0;
    int32_t rc = ns_session_generate(session, prompt, 64, 0.0f, out_buf, sizeof(out_buf), &written);
    if (rc != NS_OK) {
        fprintf(stderr, "ns_session_generate failed (%d): %s\n", rc, ns_last_error());
    } else {
        printf("\nGenerated (%zu bytes):\n%s\n", written, out_buf);
    }

    ns_session_free(session);
    ns_model_free(model);
    return (rc == NS_OK) ? 0 : 4;
}
