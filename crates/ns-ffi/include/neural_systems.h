#ifndef NEURAL_SYSTEMS_RUNTIME_H
#define NEURAL_SYSTEMS_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NS_OK 0
#define NS_ERR_NULL_PTR (-1)
#define NS_ERR_INVALID_UTF8 (-2)
#define NS_ERR_RUNTIME (-3)
#define NS_ERR_BUFFER_TOO_SMALL (-4)
#define NS_ERR_PANIC (-5)

typedef struct NsModel NsModel;
typedef struct NsSession NsSession;
typedef struct NsText NsText;

const char* ns_version(void);
const char* ns_last_error(void);

int32_t ns_model_load(
    const char* weights_path,
    const char* tokenizer_path,
    size_t num_threads,
    NsModel** out_model
);

void ns_model_free(NsModel* model);

int32_t ns_session_create(const NsModel* model, NsSession** out_session);

int32_t ns_session_reset(NsSession* session);

int32_t ns_session_generate(
    NsSession* session,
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
 * ns_model_load, ns_session_create, and ns_session_generate_text clear them on
 * failure. Do not call concurrently using the same session. */
int32_t ns_session_generate_text(
    NsSession* session, const char* prompt, size_t max_tokens,
    float temperature, NsText** out_text
);
/* Read-only, length-delimited bytes, NOT a C string: embedded NUL is possible.
 * A null handle yields NULL and length zero. out_len is optional. */
const uint8_t* ns_text_data(const NsText* text, size_t* out_len);
/* Free exactly once (NULL is a no-op). Invalidates all views of this handle. */
void ns_text_free(NsText* text);

void ns_session_free(NsSession* session);

#ifdef __cplusplus
}
#endif

#endif /* NEURAL_SYSTEMS_RUNTIME_H */
