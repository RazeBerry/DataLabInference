#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static const char * kDefaultPrompt =
    "OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000).";

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static bool parse_json_string(const std::string & s, size_t & pos, std::string & out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > s.size()) return false;
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = s[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80) out.push_back((char)cp);
                    else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static bool parse_flat_json_obj(const std::string & line, std::unordered_map<std::string, std::string> & kv) {
    kv.clear();
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '\r' || line[pos] == '\n')) ++pos;
    };
    skip_ws();
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    while (pos < line.size()) {
        skip_ws();
        if (pos < line.size() && line[pos] == '}') return true;
        std::string key, val;
        if (!parse_json_string(line, pos, key)) return false;
        skip_ws();
        if (pos >= line.size() || line[pos] != ':') return false;
        ++pos;
        skip_ws();
        if (!parse_json_string(line, pos, val)) return false;
        kv[key] = std::move(val);
        skip_ws();
        if (pos < line.size() && line[pos] == ',') { ++pos; continue; }
        if (pos < line.size() && line[pos] == '}') return true;
        return false;
    }
    return false;
}

static bool is_runaway(const std::string & tail) {
    const int n = (int)tail.size();
    if (n < 600) return false;
    const int max_p = std::min(250, n / 4);
    for (int p = 1; p <= max_p; ++p) {
        int repeats = std::max((600 + p - 1) / p, (int)(4.0 * (1.0 + 3.0 / p)) + 1);
        int need = p * repeats;
        if (need > n) continue;
        bool ok = true;
        for (int i = n - need; i < n - p; ++i) {
            if (tail[i] != tail[i + p]) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

static llama_token argmax_logits(const float * logits, int n_vocab) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return (llama_token)best;
}

static std::string token_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string big((size_t)(-n), '\0');
        int n2 = llama_token_to_piece(vocab, tok, big.data(), (int32_t)big.size(), 0, true);
        if (n2 > 0) big.resize((size_t)n2);
        else big.clear();
        return big;
    }
    return std::string(buf, (size_t)n);
}

static void strip_end_markers(std::string & s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) s.pop_back();
    const char * markers[] = { "<|im_end!>", "<|im_end|>", "<|endoftext|>" };
    for (const char * m : markers) {
        size_t ml = std::strlen(m);
        if (s.size() >= ml && s.compare(s.size() - ml, ml, m) == 0) {
            s.resize(s.size() - ml);
            while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) s.pop_back();
            break;
        }
    }
}

static void quiet_log_cb(ggml_log_level level, const char * text, void * user_data) {
    bool verbose = user_data && (*(bool *)user_data);
    if (verbose || level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

struct Task {
    std::string page_id;
    std::string image_path;
};

struct Slot {
    bool active = false;
    int task_idx = -1;
    llama_pos pos = 0;
    llama_token pending_tok = LLAMA_TOKEN_NULL;
    int gen_count = 0;
    int32_t prompt_tokens = 0;
    std::string text;
    std::string tail;
    int unchecked_chars = 0;
    double t_start_ms = 0.0;
};

int main(int argc, char ** argv) {
    std::string model_path;
    std::string mmproj_path;
    std::string tasks_path;
    std::string output_path;
    std::string prompt_text = kDefaultPrompt;
    int n_slots = 8;
    int n_ctx = 53248;
    int n_batch = 1024;
    int n_ubatch = 512;
    int mtmd_batch_max = 4096;
    int max_tokens = 12288;
    int n_threads = 10;
    bool q8_kv = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        auto arg = [&](const char * flag) { return std::strcmp(argv[i], flag) == 0 && i + 1 < argc; };
        if (arg("--model")) model_path = argv[++i];
        else if (arg("--mmproj")) mmproj_path = argv[++i];
        else if (arg("--tasks")) tasks_path = argv[++i];
        else if (arg("--output")) output_path = argv[++i];
        else if (arg("--prompt")) prompt_text = argv[++i];
        else if (arg("--slots")) n_slots = std::atoi(argv[++i]);
        else if (arg("--ctx")) n_ctx = std::atoi(argv[++i]);
        else if (arg("--batch")) n_batch = std::atoi(argv[++i]);
        else if (arg("--ubatch")) n_ubatch = std::atoi(argv[++i]);
        else if (arg("--mtmd-batch-max-tokens")) mtmd_batch_max = std::atoi(argv[++i]);
        else if (arg("--max-tokens")) max_tokens = std::atoi(argv[++i]);
        else if (arg("--threads")) n_threads = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--q8-kv") == 0) q8_kv = true;
        else if (std::strcmp(argv[i], "--verbose") == 0) verbose = true;
    }

    if (model_path.empty() || mmproj_path.empty() || tasks_path.empty() || output_path.empty()) {
        std::fprintf(stderr, "Usage: datalab-infer-native --model M --mmproj P --tasks T.jsonl --output O.jsonl [opts]\n");
        return 2;
    }

    llama_log_set(quiet_log_cb, &verbose);
    mtmd_helper_log_set(quiet_log_cb, &verbose);

    std::vector<Task> tasks;
    {
        std::ifstream ifs(tasks_path);
        if (!ifs) {
            std::fprintf(stderr, "Failed to open tasks file: %s\n", tasks_path.c_str());
            return 1;
        }
        std::string line;
        std::unordered_map<std::string, std::string> kv;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            if (!parse_flat_json_obj(line, kv)) {
                std::fprintf(stderr, "Invalid task JSONL line\n");
                return 1;
            }
            tasks.push_back({kv["page_id"], kv["image_path"]});
        }
    }

    double t_init0 = now_ms();
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    mtmd_context_params mcparams = mtmd_context_params_default();
    mcparams.use_gpu = true;
    mcparams.print_timings = false;
    mcparams.n_threads = n_threads;
    mcparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    mcparams.warmup = true;
    mcparams.batch_max_tokens = mtmd_batch_max;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mcparams);
    if (!mctx) {
        std::fprintf(stderr, "Failed to load mmproj: %s\n", mmproj_path.c_str());
        llama_model_free(model);
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)n_batch;
    cparams.n_ubatch = (uint32_t)n_ubatch;
    cparams.n_seq_max = (uint32_t)n_slots;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.kv_unified = true;
    cparams.offload_kqv = true;
    cparams.no_perf = true;
    if (q8_kv) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to initialize llama_context\n");
        mtmd_free(mctx);
        llama_model_free(model);
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx);

    const std::string full_prompt =
        std::string("<|im_start|>user\n") + mtmd_default_marker() + prompt_text + "<|im_end|>\n<|im_start|>assistant\n";

    std::ofstream ofs(output_path);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open output file: %s\n", output_path.c_str());
        return 1;
    }

    double t_run0 = now_ms();
    std::fprintf(stderr, "[datalab-native] init=%.1f ms slots=%d ctx=%d batch=%d ubatch=%d q8_kv=%d pages=%zu\n",
                 t_run0 - t_init0, n_slots, n_ctx, n_batch, n_ubatch, (int)q8_kv, tasks.size());

    std::vector<Slot> slots((size_t)n_slots);
    int next_task = 0;
    int completed = 0;
    int64_t total_gen_tokens = 0;
    double total_prefill_ms = 0.0;
    double total_decode_ms = 0.0;

    llama_batch batch = llama_batch_init(std::max(n_batch, n_slots), 0, 1);

    auto finish_slot = [&](Slot & sl, const char * reason) {
        double elapsed_ms = now_ms() - sl.t_start_ms;
        if (std::strcmp(reason, "loop") != 0) strip_end_markers(sl.text);
        const Task & tk = tasks[sl.task_idx];
        ofs << "{\"page_id\":\"" << json_escape(tk.page_id)
            << "\",\"finish_reason\":\"" << reason
            << "\",\"prompt_tokens\":" << sl.prompt_tokens
            << ",\"tokens\":" << sl.gen_count
            << ",\"elapsed_ms\":" << elapsed_ms
            << ",\"raw\":\"" << json_escape(sl.text) << "\"}\n";
        ofs.flush();

        total_gen_tokens += sl.gen_count;
        llama_memory_seq_rm(mem, (llama_seq_id)(&sl - slots.data()), -1, -1);
        sl.active = false;
        sl.task_idx = -1;
        sl.text.clear();
        sl.tail.clear();
        ++completed;
    };

    auto push_token = [&](Slot & sl, llama_token tok) -> const char * {
        if (llama_vocab_is_eog(vocab, tok)) return "stop";
        ++sl.gen_count;
        std::string piece = token_piece(vocab, tok);
        sl.text += piece;
        sl.tail += piece;
        if (sl.tail.size() > 1400) sl.tail.erase(0, sl.tail.size() - 1250);
        sl.unchecked_chars += (int)piece.size();
        if (sl.unchecked_chars >= 64) {
            sl.unchecked_chars = 0;
            if (is_runaway(sl.tail)) return "loop";
        }
        if (sl.gen_count >= max_tokens) return "length";
        return nullptr;
    };

    while (completed < (int)tasks.size()) {
        for (int s = 0; s < n_slots && next_task < (int)tasks.size(); ++s) {
            Slot & sl = slots[s];
            if (sl.active) continue;

            int tidx = next_task++;
            const Task & tk = tasks[tidx];
            sl.active = true;
            sl.task_idx = tidx;
            sl.pos = 0;
            sl.gen_count = 0;
            sl.text.clear();
            sl.tail.clear();
            sl.unchecked_chars = 0;
            sl.t_start_ms = now_ms();

            llama_memory_seq_rm(mem, s, -1, -1);

            double tp0 = now_ms();
            mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
            mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(mctx, tk.image_path.c_str(), false, opt);
            if (!bw.bitmap) {
                std::fprintf(stderr, "Failed to load image: %s\n", tk.image_path.c_str());
                return 1;
            }

            mtmd_input_text inp = { full_prompt.c_str(), full_prompt.size(), false, true };
            mtmd_input_chunks * chunks = mtmd_input_chunks_init();
            const mtmd_bitmap * bmps[1] = { bw.bitmap };
            if (mtmd_tokenize(mctx, chunks, &inp, bmps, 1) != 0) {
                std::fprintf(stderr, "mtmd_tokenize failed for %s\n", tk.page_id.c_str());
                return 1;
            }
            sl.prompt_tokens = (int32_t)mtmd_helper_get_n_tokens(chunks);
            llama_pos new_n_past = 0;
            int32_t erc = mtmd_helper_eval_chunks(mctx, ctx, chunks, 0, s, n_batch, true, &new_n_past);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bw.bitmap);
            if (erc != 0) {
                std::fprintf(stderr, "mtmd_helper_eval_chunks failed rc=%d for %s\n", erc, tk.page_id.c_str());
                return 1;
            }
            total_prefill_ms += (now_ms() - tp0);
            sl.pos = new_n_past;

            llama_token first = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
            if (const char * done = push_token(sl, first)) {
                finish_slot(sl, done);
            } else {
                sl.pending_tok = first;
            }
        }

        batch.n_tokens = 0;
        std::vector<int> active_slots;
        active_slots.reserve((size_t)n_slots);
        for (int s = 0; s < n_slots; ++s) {
            Slot & sl = slots[s];
            if (!sl.active) continue;
            int idx = batch.n_tokens++;
            batch.token[idx] = sl.pending_tok;
            batch.pos[idx] = sl.pos;
            batch.n_seq_id[idx] = 1;
            batch.seq_id[idx][0] = s;
            batch.logits[idx] = 1;
            active_slots.push_back(s);
        }
        if (active_slots.empty()) continue;

        double td0 = now_ms();
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode failed\n");
            return 1;
        }
        for (size_t i = 0; i < active_slots.size(); ++i) {
            Slot & sl = slots[active_slots[i]];
            llama_token tok = argmax_logits(llama_get_logits_ith(ctx, (int)i), n_vocab);
            if (const char * done = push_token(sl, tok)) {
                finish_slot(sl, done);
            } else {
                sl.pos += 1;
                sl.pending_tok = tok;
            }
        }
        total_decode_ms += (now_ms() - td0);
    }

    double run_s = (now_ms() - t_run0) / 1000.0;
    std::fprintf(stderr,
                 "[datalab-native] done pages=%zu run_s=%.2f s/pg=%.3f prefill_s=%.2f decode_s=%.2f gen_tok=%lld tok/s=%.1f\n",
                 tasks.size(), run_s, run_s / std::max<size_t>(1, tasks.size()),
                 total_prefill_ms / 1000.0, total_decode_ms / 1000.0,
                 (long long)total_gen_tokens,
                 total_decode_ms > 0 ? (double)total_gen_tokens / (total_decode_ms / 1000.0) : 0.0);

    llama_batch_free(batch);
    llama_free(ctx);
    mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
