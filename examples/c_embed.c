/* Minimal C embedding example for NeuroCore Runtime C ABI (`nc_ffi.dll` / `libnc_ffi.so`).
 *
 * Build on Windows (MinGW / GCC):
 *   gcc -Iinclude examples/c_embed.c -Llib -lnc_ffi -o c_embed.exe
 * Build on Windows (MSVC Developer Prompt):
 *   cl /Iinclude examples\c_embed.c lib\nc_ffi.dll.lib /Fe:c_embed.exe
 */

#include <stdio.h>
#include <stdlib.h>
#include "neurocore.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_path> [prompt]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* prompt = (argc >= 3) ? argv[2] : "Explain ownership in Rust.";

    printf("NeuroCore Runtime C ABI version: %s\n", nc_version());

    NcModel* model = NULL;
    if (nc_model_load(model_path, NULL, 0, &model) != NC_OK) {
        fprintf(stderr, "nc_model_load failed: %s\n", nc_last_error());
        return 2;
    }

    NcSession* session = NULL;
    if (nc_session_create(model, &session) != NC_OK) {
        fprintf(stderr, "nc_session_create failed: %s\n", nc_last_error());
        nc_model_free(model);
        return 3;
    }

    char out_buf[4096];
    size_t written = 0;
    int32_t rc = nc_session_generate(session, prompt, 64, 0.0f, out_buf, sizeof(out_buf), &written);
    if (rc != NC_OK) {
        fprintf(stderr, "nc_session_generate failed (%d): %s\n", rc, nc_last_error());
    } else {
        printf("\nGenerated (%zu bytes):\n%s\n", written, out_buf);
    }

    nc_session_free(session);
    nc_model_free(model);
    return (rc == NC_OK) ? 0 : 4;
}
