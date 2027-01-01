#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(AMPERE_BRIDGE_EXPORTS)
#    define AMPERE_API extern "C" __declspec(dllexport)
#  else
#    define AMPERE_API extern "C" __declspec(dllimport)
#  endif
#else
#  define AMPERE_API extern "C" __attribute__((visibility("default")))
#endif

struct ampere_engine;
typedef struct ampere_engine ampere_engine_t;

typedef void (*ampere_log_cb)(int level, const char * text, void * user_data);
typedef void (*ampere_progress_cb)(int percent, void * user_data);
typedef void (*ampere_head_cb)(int status, const char * content_type, int is_stream, void * user_data);
/* Return 0 to continue streaming, non-zero to cancel. */
typedef int  (*ampere_chunk_cb)(const char * data, size_t len, void * user_data);

AMPERE_API uint32_t ampere_bridge_version(void);

AMPERE_API int ampere_bridge_set_env(const char * key, const char * val);

AMPERE_API void ampere_bridge_set_log_cb(ampere_log_cb cb, void * user_data);

AMPERE_API ampere_engine_t * ampere_engine_create(
    int argc,
    const char * const * argv,
    ampere_progress_cb progress_cb,
    void * progress_ud,
    char * err_buf,
    size_t err_cap);

AMPERE_API int ampere_engine_request(
    ampere_engine_t * engine,
    const char * method,
    const char * path,
    const char * query,
    const char * body,
    size_t body_len,
    const char * const * header_keys,
    const char * const * header_vals,
    size_t n_headers,
    const volatile int * cancel_flag,
    ampere_head_cb head_cb,
    ampere_chunk_cb chunk_cb,
    void * user_data,
    char * err_buf,
    size_t err_cap);

AMPERE_API void ampere_engine_mmproj_status(ampere_engine_t * engine, int * out_loaded, int * out_lazy);
AMPERE_API int  ampere_engine_ensure_mmproj(ampere_engine_t * engine, char * err_buf, size_t err_cap);
AMPERE_API int  ampere_engine_unload_mmproj(ampere_engine_t * engine, char * err_buf, size_t err_cap);

AMPERE_API void ampere_engine_eom_guard_stats(ampere_engine_t * engine, int * out_enabled, uint64_t * out_triggers);

AMPERE_API void ampere_engine_thinking_guard_stats(
    ampere_engine_t * engine,
    int * out_loop_tokens,
    int * out_max_codeblocks,
    uint64_t * out_loop_triggers,
    uint64_t * out_codeblock_triggers);

AMPERE_API void ampere_engine_destroy(ampere_engine_t * engine);
