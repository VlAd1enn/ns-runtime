#ifndef NEUROCORE_RUNTIME_H
#define NEUROCORE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NC_OK 0
#define NC_ERR_NULL_PTR (-1)
#define NC_ERR_INVALID_UTF8 (-2)
#define NC_ERR_RUNTIME (-3)
#define NC_ERR_BUFFER_TOO_SMALL (-4)
#define NC_ERR_PANIC (-5)

typedef struct NcModel NcModel;
typedef struct NcSession NcSession;
typedef struct NcText NcText;

const char* nc_version(void);
const char* nc_last_error(void);

int32_t nc_model_load(
    const char* weights_path,
    const char* tokenizer_path,
    size_t num_threads,
    NcModel** out_model
);

void nc_model_free(NcModel* model);

int32_t nc_session_create(const NcModel* model, NcSession** out_session);

int32_t nc_session_reset(NcSession* session);

int32_t nc_session_generate(
    NcSession* session,
    const char* prompt,
    size_t max_tokens,
    float temperature,
    char* out_buf,
    size_t out_buf_len,
    size_t* out_written
);

/* Generate once without an application-sized output buffer. On success out_text
 * owns the complete UTF-8 result and may outlive the session and model. All
 * output handle slots must be fresh (not the sole reference to a live handle);
 * nc_model_load, nc_session_create, and nc_session_generate_text clear them on
 * failure. Do not call concurrently using the same session. */
int32_t nc_session_generate_text(
    NcSession* session, const char* prompt, size_t max_tokens,
    float temperature, NcText** out_text
);
/* Read-only, length-delimited bytes, NOT a C string: embedded NUL is possible.
 * A null handle yields NULL and length zero. out_len is optional. */
const uint8_t* nc_text_data(const NcText* text, size_t* out_len);
/* Free exactly once (NULL is a no-op). Invalidates all views of this handle. */
void nc_text_free(NcText* text);

void nc_session_free(NcSession* session);

#ifdef __cplusplus
}
#endif

#endif /* NEUROCORE_RUNTIME_H */
