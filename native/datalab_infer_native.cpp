#include "argmax_logits.h"
#include "llama-cpp.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

static const char * kDefaultPrompt =
    "OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000).";

static constexpr int    kMinCtx     = 53248; // default unified KV cells...
static constexpr int    kCtxPerSlot = 6656;  // ...raised to this many per slot above 8 slots
static constexpr size_t kMaxQueued  = 2;     // pages decoded and tokenized ahead of the GPU loop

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
        if (pos < line.size() && line[pos] != '"') {
            const size_t end = line.find_first_not_of("0123456789", pos);
            val = line.substr(pos, end - pos);
            if (val.empty()) return false;
            pos += val.size();
        } else if (!parse_json_string(line, pos, val)) {
            return false;
        }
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
    // Set when image_path holds headerless 8-bit pixels (interleaved RGB or single-channel grey)
    // instead of an encoded image file.
    int raw_width = 0;
    int raw_height = 0;
};

struct PreparedPage {
    mtmd::input_chunks_ptr chunks;
    std::string error;
};

static mtmd::bitmap_ptr load_raw_bitmap(const Task & task) {
    std::ifstream ifs(task.image_path, std::ios::binary | std::ios::ate);
    const size_t n_px = (size_t)task.raw_width * (size_t)task.raw_height;
    const size_t n_bytes = ifs ? (size_t)ifs.tellg() : 0;
    if (n_px == 0 || (n_bytes != n_px && n_bytes != 3 * n_px)) return nullptr;
    std::vector<char> px(n_bytes);
    if (!ifs.seekg(0).read(px.data(), (std::streamsize)n_bytes)) return nullptr;
    if (px.size() == n_px) {
        std::vector<char> rgb(3 * n_px);
        for (size_t i = 0; i < n_px; ++i) rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = px[i];
        px.swap(rgb);
    }
    return mtmd::bitmap_ptr(mtmd_bitmap_init((uint32_t)task.raw_width, (uint32_t)task.raw_height,
                                             reinterpret_cast<const unsigned char *>(px.data())));
}

static PreparedPage prepare_page(const mtmd_context * mctx, const Task & task, const std::string & prompt) {
    PreparedPage page;
    mtmd::bitmap_ptr bitmap;
    if (task.raw_width || task.raw_height) {
        bitmap = load_raw_bitmap(task);
    } else {
        bitmap.reset(mtmd_helper_bitmap_init_from_file(mctx, task.image_path.c_str(), false,
                                                       mtmd_helper_init_opt_default()).bitmap);
    }
    if (!bitmap) {
        page.error = "Failed to load image: " + task.image_path;
        return page;
    }
    const mtmd_input_text text = { prompt.c_str(), prompt.size(), false, true };
    const mtmd_bitmap * bitmaps[1] = { bitmap.get() };
    page.chunks.reset(mtmd_input_chunks_init());
    if (mtmd_tokenize(mctx, page.chunks.get(), &text, bitmaps, 1) != 0) {
        page.error = "mtmd_tokenize failed for " + task.page_id;
    }
    return page;
}

// Decodes and tokenizes pages on one background thread, in task order, at most kMaxQueued ahead.
// Only mtmd's documented thread-safe calls run here; encoding and decoding stay on the caller's thread.
class PagePrefetcher {
public:
    PagePrefetcher(const mtmd_context * mctx, const std::vector<Task> & tasks, const std::string & prompt)
        : worker_([this, mctx, &tasks, &prompt] { run(mctx, tasks, prompt); }) {}

    ~PagePrefetcher() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }

    // Next page in task order. Call at most once per task, and not again after a page with an error.
    PreparedPage pop() {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return !ready_.empty(); });
        PreparedPage page = std::move(ready_.front());
        ready_.pop_front();
        lock.unlock();
        cv_.notify_all();
        return page;
    }

    double busy_ms() {
        std::lock_guard<std::mutex> lock(mu_);
        return busy_ms_;
    }

private:
    void run(const mtmd_context * mctx, const std::vector<Task> & tasks, const std::string & prompt) {
        for (const Task & task : tasks) {
            {
                // Wait for room before preparing, so preprocessed pixels never exceed kMaxQueued pages.
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return stop_ || ready_.size() < kMaxQueued; });
                if (stop_) return;
            }
            const double t0 = now_ms();
            PreparedPage page = prepare_page(mctx, task, prompt);
            const bool failed = !page.error.empty();
            {
                std::lock_guard<std::mutex> lock(mu_);
                busy_ms_ += now_ms() - t0;
                ready_.push_back(std::move(page));
            }
            cv_.notify_all();
            if (failed) return;
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<PreparedPage> ready_;
    double busy_ms_ = 0.0;
    bool stop_ = false;
    std::thread worker_; // last member: starts only once the state above exists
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
    int n_ctx = 0; // 0: derived from n_slots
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

    if (model_path.empty() || mmproj_path.empty() || tasks_path.empty() || output_path.empty() || n_slots < 1) {
        std::fprintf(stderr, "Usage: datalab-infer-native --model M --mmproj P --tasks T.jsonl --output O.jsonl [opts]\n");
        return 2;
    }
    if (n_ctx <= 0) n_ctx = std::max(kMinCtx, kCtxPerSlot * n_slots);
    n_batch = std::max(n_batch, n_slots); // one decode step submits a token per slot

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
            tasks.push_back({kv["page_id"], kv["image_path"], std::atoi(kv["width"].c_str()), std::atoi(kv["height"].c_str())});
        }
    }

    double t_init0 = now_ms();
    // Declared in dependency order: every return path below unwinds context, projector, model, backend.
    struct Backend {
        Backend() { llama_backend_init(); }
        ~Backend() { llama_backend_free(); }
    } backend;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mparams));
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);

    mtmd_context_params mcparams = mtmd_context_params_default();
    mcparams.use_gpu = true;
    mcparams.print_timings = false;
    mcparams.n_threads = n_threads;
    mcparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    mcparams.warmup = true;
    mcparams.batch_max_tokens = mtmd_batch_max;
    mtmd::context_ptr mctx(mtmd_init_from_file(mmproj_path.c_str(), model.get(), mcparams));
    if (!mctx) {
        std::fprintf(stderr, "Failed to load mmproj: %s\n", mmproj_path.c_str());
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

    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        std::fprintf(stderr, "Failed to initialize llama_context\n");
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx.get());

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
    std::vector<int> active_slots;
    active_slots.reserve(slots.size());
    int next_task = 0;
    int completed = 0;
    int64_t total_gen_tokens = 0;
    double total_prefill_ms = 0.0;
    double total_decode_ms = 0.0;
    double total_wait_ms = 0.0;

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    PagePrefetcher prefetcher(mctx.get(), tasks, full_prompt);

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

            PreparedPage page = prefetcher.pop();
            if (!page.error.empty()) {
                std::fprintf(stderr, "%s\n", page.error.c_str());
                return 1;
            }
            double tp0 = now_ms();
            total_wait_ms += tp0 - sl.t_start_ms;

            sl.prompt_tokens = (int32_t)mtmd_helper_get_n_tokens(page.chunks.get());
            llama_pos new_n_past = 0;
            int32_t erc = mtmd_helper_eval_chunks(mctx.get(), ctx.get(), page.chunks.get(), 0, s, n_batch, true, &new_n_past);
            if (erc != 0) {
                std::fprintf(stderr, "mtmd_helper_eval_chunks failed rc=%d for %s\n", erc, tk.page_id.c_str());
                return 1;
            }
            total_prefill_ms += (now_ms() - tp0);
            sl.pos = new_n_past;

            llama_token first = argmax_logits_neon(llama_get_logits_ith(ctx.get(), -1), n_vocab);
            if (const char * done = push_token(sl, first)) {
                finish_slot(sl, done);
            } else {
                sl.pending_tok = first;
            }
        }

        llama_batch_ext_clear(batch.get());
        active_slots.clear();
        for (int s = 0; s < n_slots; ++s) {
            const Slot & sl = slots[s];
            if (!sl.active) continue;
            const int32_t idx = llama_batch_ext_add_token(batch.get(), s, sl.pending_tok);
            llama_batch_ext_set_pos(batch.get(), idx, &sl.pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
            active_slots.push_back(s);
        }
        if (active_slots.empty()) continue;

        double td0 = now_ms();
        const int32_t drc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (drc != 0) {
            std::fprintf(stderr, "llama_process failed rc=%d%s\n", drc,
                         drc == 1 ? " (KV cache full: raise --ctx or lower --slots)" : "");
            return 1;
        }
        for (size_t i = 0; i < active_slots.size(); ++i) {
            Slot & sl = slots[active_slots[i]];
            llama_token tok = argmax_logits_neon(llama_get_logits_ith(ctx.get(), (int)i), n_vocab);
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
                 "[datalab-native] done pages=%zu run_s=%.2f s/pg=%.3f prefill_s=%.2f decode_s=%.2f gen_tok=%lld tok/s=%.1f prep_s=%.2f prep_wait_s=%.2f\n",
                 tasks.size(), run_s, run_s / std::max<size_t>(1, tasks.size()),
                 total_prefill_ms / 1000.0, total_decode_ms / 1000.0,
                 (long long)total_gen_tokens,
                 total_decode_ms > 0 ? (double)total_gen_tokens / (total_decode_ms / 1000.0) : 0.0,
                 prefetcher.busy_ms() / 1000.0, total_wait_ms / 1000.0);
    return 0;
}
