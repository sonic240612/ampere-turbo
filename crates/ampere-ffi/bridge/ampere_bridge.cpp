#define AMPERE_BRIDGE_EXPORTS
#include "ampere_bridge.h"

#include "server-context.h"
#include "server-http.h"
#include "server-common.h"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "reasoning-budget.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::mutex g_log_mutex;
ampere_log_cb g_log_cb = nullptr;
void * g_log_ud = nullptr;
std::once_flag g_backend_once;

void write_err(char * err_buf, size_t err_cap, const std::string & msg) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    const size_t n = std::min(msg.size(), err_cap - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

void bridge_ggml_log_trampoline(enum ggml_log_level level, const char * text, void *) {
    if (!text) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_log_mutex);
    if (g_log_cb) {
        g_log_cb(static_cast<int>(level), text, g_log_ud);
    }
}

void parse_query_params(const std::string & query, std::map<std::string, std::string> & params) {
    size_t start = 0;
    while (start < query.size()) {
        const size_t amp = query.find('&', start);
        const std::string part = query.substr(start, amp == std::string::npos ? std::string::npos : amp - start);
        if (!part.empty()) {
            const size_t eq = part.find('=');
            if (eq == std::string::npos) {
                params[part] = "";
            } else {
                params[part.substr(0, eq)] = part.substr(eq + 1);
            }
        }
        if (amp == std::string::npos) {
            break;
        }
        start = amp + 1;
    }
}

server_http_res_ptr make_error_res(int status, const std::string & message, const std::string & type) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->content_type = "application/json; charset=utf-8";
    json body = {
        {"error", {
            {"message", message},
            {"type", type},
            {"code", status},
        }}
    };
    res->data = body.dump();
    return res;
}

} // namespace

struct ampere_engine {
    common_params params;
    server_context ctx_server;
    std::unique_ptr<server_routes> routes;
    std::thread loop_thread;
    std::atomic<bool> started{false};
    std::atomic<bool> destroyed{false};
    ampere_progress_cb progress_cb = nullptr;
    void * progress_ud = nullptr;

    ~ampere_engine() {
        stop();
    }

    void stop() {
        if (destroyed.exchange(true)) {
            return;
        }
        ctx_server.terminate();
        if (loop_thread.joinable()) {
            loop_thread.join();
        }
        routes.reset();
    }
};

AMPERE_API uint32_t ampere_bridge_version(void) {
    return 2;
}

AMPERE_API int ampere_bridge_set_env(const char * key, const char * val) {
    if (!key || !*key) {
        return -1;
    }
    const char * v = val ? val : "";
#if defined(_WIN32)
    return _putenv_s(key, v);
#else
    if (!*v) {
        return unsetenv(key);
    }
    return setenv(key, v, 1);
#endif
}

AMPERE_API void ampere_bridge_set_log_cb(ampere_log_cb cb, void * user_data) {
    std::lock_guard<std::mutex> lk(g_log_mutex);
    g_log_cb = cb;
    g_log_ud = user_data;
    if (cb) {
        llama_log_set(bridge_ggml_log_trampoline, nullptr);
        mtmd_helper_log_set(bridge_ggml_log_trampoline, nullptr);
    } else {
        llama_log_set(common_log_default_callback, nullptr);
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }
}

AMPERE_API ampere_engine_t * ampere_engine_create(
    int argc,
    const char * const * argv,
    ampere_progress_cb progress_cb,
    void * progress_ud,
    char * err_buf,
    size_t err_cap) {
    try {
        std::call_once(g_backend_once, []() {
            common_init();
            llama_backend_init();
            ggml_backend_load_all();
        });

        {
            std::lock_guard<std::mutex> lk(g_log_mutex);
            if (g_log_cb) {
                llama_log_set(bridge_ggml_log_trampoline, nullptr);
                mtmd_helper_log_set(bridge_ggml_log_trampoline, nullptr);
            }
        }

        auto engine = std::make_unique<ampere_engine>();
        engine->progress_cb = progress_cb;
        engine->progress_ud = progress_ud;

        std::vector<std::string> arg_storage;
        std::vector<char *> argv_mut;
        arg_storage.reserve(static_cast<size_t>(argc > 0 ? argc : 0) + 1);
        argv_mut.reserve(static_cast<size_t>(argc > 0 ? argc : 0) + 1);

        if (argc <= 0 || !argv) {
            arg_storage.emplace_back("ampere-bridge");
            argv_mut.push_back(arg_storage.back().data());
        } else {
            for (int i = 0; i < argc; ++i) {
                arg_storage.emplace_back(argv[i] ? argv[i] : "");
            }
            for (auto & s : arg_storage) {
                argv_mut.push_back(s.data());
            }
        }

        if (!common_params_parse(static_cast<int>(argv_mut.size()), argv_mut.data(), engine->params, LLAMA_EXAMPLE_SERVER)) {
            write_err(err_buf, err_cap, "common_params_parse failed for provided arguments");
            return nullptr;
        }

        engine->params.n_parallel = std::max(1, engine->params.n_parallel);
        auto model_name = engine->params.model.get_name();
        if (engine->params.model_alias.empty() && !model_name.empty()) {
            engine->params.model_alias.insert(model_name);
        }

        engine->routes = std::make_unique<server_routes>(engine->params, engine->ctx_server);

        engine->ctx_server.set_state_callback([e = engine.get()](server_state state, json payload) {
            if (!e->progress_cb) {
                return;
            }
            if (state == SERVER_STATE_LOADING) {
                int pct = -1;
                if (payload.is_number()) {
                    pct = static_cast<int>(payload.get<double>() * 100.0);
                } else if (payload.is_object() && payload.contains("progress") && payload["progress"].is_number()) {
                    pct = static_cast<int>(payload["progress"].get<double>() * 100.0);
                }
                if (pct >= 0) {
                    if (pct > 100) pct = 100;
                    e->progress_cb(pct, e->progress_ud);
                }
            } else if (state == SERVER_STATE_READY) {
                e->progress_cb(100, e->progress_ud);
            }
        });

        if (progress_cb) {
            progress_cb(5, progress_ud);
        }

        if (!engine->ctx_server.load_model(engine->params)) {
            write_err(err_buf, err_cap, "server_context::load_model failed (check model path and GPU memory)");
            return nullptr;
        }
        common_reasoning_budget_reset_guard_stats();

        engine->routes->update_meta(engine->ctx_server);

        if (progress_cb) {
            progress_cb(100, progress_ud);
        }

        engine->started.store(true);
        engine->loop_thread = std::thread([e = engine.get()]() {
            e->ctx_server.start_loop();
        });

        return engine.release();
    } catch (const std::exception & ex) {
        write_err(err_buf, err_cap, std::string("ampere_engine_create exception: ") + ex.what());
        return nullptr;
    } catch (...) {
        write_err(err_buf, err_cap, "ampere_engine_create unknown exception");
        return nullptr;
    }
}

AMPERE_API int ampere_engine_request(
    ampere_engine_t * engine,
    const char * method_c,
    const char * path_c,
    const char * query_c,
    const char * body_c,
    size_t body_len,
    const char * const * header_keys,
    const char * const * header_vals,
    size_t n_headers,
    const volatile int * cancel_flag,
    ampere_head_cb head_cb,
    ampere_chunk_cb chunk_cb,
    void * user_data,
    char * err_buf,
    size_t err_cap) {
    if (!engine || !method_c || !path_c || !head_cb || !chunk_cb) {
        write_err(err_buf, err_cap, "invalid null argument to ampere_engine_request");
        return -1;
    }
    if (engine->destroyed.load() || !engine->routes) {
        write_err(err_buf, err_cap, "engine is shut down");
        return -1;
    }

    try {
        const std::string method(method_c);
        const std::string path(path_c);
        const std::string query(query_c ? query_c : "");

        std::function<bool()> should_stop = [cancel_flag, engine]() -> bool {
            if (engine->destroyed.load(std::memory_order_relaxed)) {
                return true;
            }
            return cancel_flag != nullptr && (*cancel_flag != 0);
        };

        server_http_req req {
            /* params       */ {},
            /* headers      */ {},
            /* path         */ path,
            /* query_string */ query,
            /* body         */ (body_c && body_len > 0) ? std::string(body_c, body_len) : std::string(),
            /* files        */ {},
            /* should_stop  */ should_stop,
        };
        parse_query_params(query, req.params);
        if (header_keys && header_vals) {
            for (size_t i = 0; i < n_headers; ++i) {
                if (header_keys[i] && header_vals[i]) {
                    req.headers[header_keys[i]] = header_vals[i];
                }
            }
        }

        server_http_context::handler_t handler;
        auto & r = *engine->routes;
        if (method == "GET") {
            if (path == "/health" || path == "/v1/health") handler = r.get_health;
            else if (path == "/metrics") handler = r.get_metrics;
            else if (path == "/props") handler = r.get_props;
            else if (path == "/models" || path == "/v1/models") handler = r.get_models;
            else if (path == "/slots") handler = r.get_slots;
            else if (path == "/lora-adapters") handler = r.get_lora_adapters;
        } else if (method == "POST") {
            if (path == "/chat/completions" || path == "/v1/chat/completions") handler = r.post_chat_completions;
            else if (path == "/v1/completions") handler = r.post_completions_oai;
            else if (path == "/completions" || path == "/completion") handler = r.post_completions;
            else if (path == "/v1/responses" || path == "/responses") handler = r.post_responses_oai;
            else if (path == "/v1/messages") handler = r.post_anthropic_messages;
            else if (path == "/v1/messages/count_tokens") handler = r.post_anthropic_count_tokens;
            else if (path == "/v1/embeddings") handler = r.post_embeddings_oai;
            else if (path == "/embeddings" || path == "/embedding") handler = r.post_embeddings;
            else if (path == "/tokenize") handler = r.post_tokenize;
            else if (path == "/detokenize") handler = r.post_detokenize;
            else if (path == "/apply-template") handler = r.post_apply_template;
            else if (path == "/infill") handler = r.post_infill;
            else if (path == "/rerank" || path == "/reranking" || path == "/v1/rerank" || path == "/v1/reranking") handler = r.post_rerank;
            else if (path == "/props") handler = r.post_props;
            else if (path == "/lora-adapters") handler = r.post_lora_adapters;
            else if (path == "/v1/chat/completions/input_tokens" || path == "/chat/completions/input_tokens") handler = r.post_chat_completions_tok;
            else if (path == "/v1/responses/input_tokens" || path == "/responses/input_tokens") handler = r.post_responses_tok_oai;
            else if (path == "/v1/chat/completions/control") handler = r.post_control;
            else if (path.rfind("/slots/", 0) == 0) {
                req.params["id_slot"] = path.substr(7);
                handler = r.post_slots;
            }
        }

        server_http_res_ptr res;
        if (!handler) {
            res = make_error_res(404, "Endpoint not found in ampere-bridge: " + method + " " + path, "not_found");
        } else {
            try {
                res = handler(req);
            } catch (const std::invalid_argument & ex) {
                res = make_error_res(400, ex.what(), "invalid_request_error");
            } catch (const common_json_error & ex) {
                res = make_error_res(400, ex.what(), "invalid_request_error");
            } catch (const std::exception & ex) {
                res = make_error_res(500, ex.what(), "server_error");
            } catch (...) {
                res = make_error_res(500, "unknown server exception", "server_error");
            }
        }

        if (!res) {
            res = make_error_res(500, "handler returned null response", "server_error");
        }

        head_cb(res->status, res->content_type.c_str(), res->is_stream() ? 1 : 0, user_data);

        if (res->is_stream()) {
            std::string chunk;
            while (!should_stop()) {
                chunk.clear();
                const bool more = res->next(chunk);
                if (!chunk.empty()) {
                    if (chunk_cb(chunk.data(), chunk.size(), user_data) != 0) {
                        break;
                    }
                }
                if (!more) {
                    break;
                }
            }
        } else if (!res->data.empty()) {
            chunk_cb(res->data.data(), res->data.size(), user_data);
        }

        res->on_complete();
        return 0;
    } catch (const std::exception & ex) {
        write_err(err_buf, err_cap, std::string("ampere_engine_request exception: ") + ex.what());
        return -1;
    } catch (...) {
        write_err(err_buf, err_cap, "ampere_engine_request unknown exception");
        return -1;
    }
}

AMPERE_API void ampere_engine_mmproj_status(ampere_engine_t * engine, int * out_loaded, int * out_lazy) {
    if (!engine) {
        if (out_loaded) *out_loaded = 0;
        if (out_lazy) *out_lazy = 0;
        return;
    }
    if (out_loaded) *out_loaded = engine->ctx_server.is_mmproj_loaded() ? 1 : 0;
    if (out_lazy) *out_lazy = engine->ctx_server.has_lazy_mmproj() ? 1 : 0;
}

AMPERE_API int ampere_engine_ensure_mmproj(ampere_engine_t * engine, char * err_buf, size_t err_cap) {
    if (!engine) {
        write_err(err_buf, err_cap, "engine is null");
        return 0;
    }
    try {
        if (!engine->ctx_server.ensure_mmproj_loaded()) {
            write_err(err_buf, err_cap, "failed to load multimodal projector");
            return 0;
        }
        return 1;
    } catch (const std::exception & ex) {
        write_err(err_buf, err_cap, ex.what());
        return 0;
    }
}

AMPERE_API int ampere_engine_unload_mmproj(ampere_engine_t * engine, char * err_buf, size_t err_cap) {
    if (!engine) {
        write_err(err_buf, err_cap, "engine is null");
        return 0;
    }
    try {
        if (!engine->ctx_server.unload_mmproj()) {
            write_err(err_buf, err_cap, "cannot unload multimodal projector while a slot is active");
            return 0;
        }
        return 1;
    } catch (const std::exception & ex) {
        write_err(err_buf, err_cap, ex.what());
        return 0;
    }
}

AMPERE_API void ampere_engine_eom_guard_stats(ampere_engine_t * engine, int * out_enabled, uint64_t * out_triggers) {
    if (!engine) {
        if (out_enabled) *out_enabled = 0;
        if (out_triggers) *out_triggers = 0;
        return;
    }
    if (out_enabled) *out_enabled = engine->ctx_server.is_eom_guard_enabled() ? 1 : 0;
    if (out_triggers) *out_triggers = engine->ctx_server.get_eom_guard_triggers();
}

AMPERE_API void ampere_engine_thinking_guard_stats(
    ampere_engine_t * engine,
    int * out_loop_tokens,
    int * out_max_codeblocks,
    uint64_t * out_loop_triggers,
    uint64_t * out_codeblock_triggers) {
    auto env_nonneg = [](const char * name, int fallback) -> int {
        const char * s = std::getenv(name);
        if (!s || !*s) return fallback;
        char * endp = nullptr;
        long v = std::strtol(s, &endp, 10);
        if (endp == s) return fallback;
        return v > 0 ? static_cast<int>(v) : 0;
    };
    if (out_loop_tokens) *out_loop_tokens = engine ? env_nonneg("AMPERE_THINKING_LOOP_TOKENS", 256) : 0;
    if (out_max_codeblocks) *out_max_codeblocks = engine ? env_nonneg("AMPERE_THINKING_MAX_CODEBLOCKS", 8) : 0;
    if (!engine) {
        if (out_loop_triggers) *out_loop_triggers = 0;
        if (out_codeblock_triggers) *out_codeblock_triggers = 0;
        return;
    }
    common_reasoning_budget_get_guard_stats(out_loop_triggers, out_codeblock_triggers);
}

AMPERE_API void ampere_engine_destroy(ampere_engine_t * engine) {
    if (!engine) {
        return;
    }
    engine->stop();
    delete engine;
}
