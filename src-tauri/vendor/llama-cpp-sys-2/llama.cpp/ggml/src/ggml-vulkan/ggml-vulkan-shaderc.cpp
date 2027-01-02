// This file doesn't use ggml-base, so that it can be built into its own shared library. Errors are returned to the caller.
#include "ggml-vulkan-shaderc.h"

#include <shaderc/shaderc.hpp>
#ifdef GGML_VULKAN_VALIDATE
#include <spirv-tools/libspirv.h>
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

static bool spv_disk_cache_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_VK_DISK_CACHE");
        if (!env || !env[0]) {
            return true;
        }
        return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
                 std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0);
    }();
    return enabled;
}

static void spv_mkdir_one(const std::string & path) {
    if (path.empty()) {
        return;
    }
#ifdef _WIN32
    _mkdir(path.c_str());
#else
    mkdir(path.c_str(), 0755);
#endif
}

static void spv_mkdir_p(const std::string & dir) {
    std::string cur;
    cur.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
        char c = dir[i];
        cur.push_back(c);
        if (c == '/' || c == '\\') {
            if (cur.size() > 1 && !(cur.size() == 3 && cur[1] == ':')) {
                spv_mkdir_one(cur);
            }
        }
    }
    spv_mkdir_one(cur);
}

static const std::string & spv_disk_cache_dir() {
    static const std::string dir = []() -> std::string {
        if (!spv_disk_cache_enabled()) {
            return {};
        }
        std::string base;
        const char * custom = std::getenv("GGML_VK_CACHE_DIR");
        if (custom && custom[0]) {
            base = custom;
        } else {
#ifdef _WIN32
            const char * local = std::getenv("LOCALAPPDATA");
            const char * tmp = std::getenv("TEMP");
            if (local && local[0]) {
                base = std::string(local) + "\\GreenCube\\vk-cache";
            } else if (tmp && tmp[0]) {
                base = std::string(tmp) + "\\greencube-vk-cache";
            }
#else
            const char * xdg = std::getenv("XDG_CACHE_HOME");
            const char * home = std::getenv("HOME");
            if (xdg && xdg[0]) {
                base = std::string(xdg) + "/greencube/vk-cache";
            } else if (home && home[0]) {
                base = std::string(home) + "/.cache/greencube/vk-cache";
            }
#endif
        }
        if (!base.empty()) {
            spv_mkdir_p(base);
#ifdef _WIN32
            const std::string spv = base + "\\spv";
#else
            const std::string spv = base + "/spv";
#endif
            spv_mkdir_p(spv);
            return spv;
        }
        return {};
    }();
    return dir;
}

static void spv_fnv1a_pair(uint64_t & h1, uint64_t & h2, const void * ptr, size_t len) {
    const uint8_t * b = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0; i < len; ++i) {
        h1 ^= static_cast<uint64_t>(b[i]);
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(b[i]) ^ static_cast<uint64_t>(i & 0xff);
        h2 *= 0x100000001b3ULL;
        h2 ^= (h2 >> 33);
    }
}

static void spv_hash_glsl_recursive(uint64_t & h1, uint64_t & h2, const char * name,
                                    const char * content, size_t len,
                                    const char * epilogue, size_t epilogue_size,
                                    std::unordered_set<std::string> & visited) {
    if (!name || !content || !visited.insert(name).second) {
        return;
    }
    const uint64_t name_len = static_cast<uint64_t>(std::strlen(name));
    const uint64_t body_len = static_cast<uint64_t>(len);
    spv_fnv1a_pair(h1, h2, &name_len, sizeof(name_len));
    spv_fnv1a_pair(h1, h2, name, static_cast<size_t>(name_len));
    spv_fnv1a_pair(h1, h2, &body_len, sizeof(body_len));
    spv_fnv1a_pair(h1, h2, content, len);

    const char * p = content;
    const char * end = content + len;
    while (p < end) {
        const char * nl = static_cast<const char *>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
        const char * line_end = nl ? nl : end;
        const char * s = p;
        while (s < line_end && (*s == ' ' || *s == '\t')) {
            ++s;
        }
        if (line_end - s > 9 && std::memcmp(s, "#include", 8) == 0) {
            const char * q1 = static_cast<const char *>(std::memchr(s + 8, '"', static_cast<size_t>(line_end - (s + 8))));
            if (q1 && q1 + 1 < line_end) {
                const char * q2 = static_cast<const char *>(std::memchr(q1 + 1, '"', static_cast<size_t>(line_end - (q1 + 1))));
                if (q2 && q2 > q1 + 1) {
                    std::string inc(q1 + 1, static_cast<size_t>(q2 - (q1 + 1)));
                    if (inc == "epilogue.glsl" && epilogue && epilogue_size > 0) {
                        spv_hash_glsl_recursive(h1, h2, inc.c_str(), epilogue, epilogue_size, epilogue, epilogue_size, visited);
                    } else {
                        size_t inc_sz = 0;
                        const char * inc_src = ggml_vk_embedded_shader_source(inc.c_str(), &inc_sz);
                        if (inc_src) {
                            spv_hash_glsl_recursive(h1, h2, inc.c_str(), inc_src, inc_sz, epilogue, epilogue_size, visited);
                        }
                    }
                }
            }
        }
        p = nl ? (nl + 1) : end;
    }
}

static std::string spv_cache_path(size_t size, const char * data, bool optimize,
                                  const char * epilogue, size_t epilogue_size, size_t n_slots) {
    const std::string & dir = spv_disk_cache_dir();
    if (dir.empty() || !data || size == 0) {
        return {};
    }
    std::istringstream recipe(std::string(data, size));
    std::string name, filename;
    bool spv16 = false;
    if (!(recipe >> name >> filename >> spv16)) {
        return {};
    }
    size_t source_size = 0;
    const char * source = ggml_vk_embedded_shader_source(filename.c_str(), &source_size);
    if (!source) {
        return {};
    }

    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    const char * fmt = "gc-spv-src-v2";
    spv_fnv1a_pair(h1, h2, fmt, std::strlen(fmt));
    spv_fnv1a_pair(h1, h2, data, size);
    const uint8_t flags[2] = { static_cast<uint8_t>(optimize ? 1 : 0), static_cast<uint8_t>(spv16 ? 1 : 0) };
    spv_fnv1a_pair(h1, h2, flags, sizeof(flags));
    const uint64_t slots_u64 = static_cast<uint64_t>(n_slots);
    spv_fnv1a_pair(h1, h2, &slots_u64, sizeof(slots_u64));
    if (epilogue && epilogue_size > 0) {
        spv_fnv1a_pair(h1, h2, epilogue, epilogue_size);
    }
    std::unordered_set<std::string> visited;
    spv_hash_glsl_recursive(h1, h2, filename.c_str(), source, source_size, epilogue, epilogue_size, visited);

    char fname[48];
    std::snprintf(fname, sizeof(fname), "%016llx_%016llx.spv",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
#ifdef _WIN32
    return dir + "\\" + fname;
#else
    return dir + "/" + fname;
#endif
}

static bool spv_cache_load(const std::string & path, std::vector<uint32_t> & words) {
    if (path.empty()) {
        return false;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const std::streamsize sz = in.tellg();
    if (sz < 20 || (sz % 4) != 0 || sz > 16 * 1024 * 1024) {
        return false;
    }
    words.resize(static_cast<size_t>(sz) / 4);
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char *>(words.data()), sz) || words[0] != 0x07230203u) {
        words.clear();
        return false;
    }
    return true;
}

static void spv_cache_save(const std::string & path, const uint32_t * words, size_t count) {
    if (path.empty() || !words || count == 0) {
        return;
    }
    static std::atomic<uint64_t> tmp_seq { 0 };
#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            return;
        }
        out.write(reinterpret_cast<const char *>(words), static_cast<std::streamsize>(count * sizeof(uint32_t)));
        out.flush();
        if (!out.good()) {
            out.close();
            std::remove(tmp_path.c_str());
            return;
        }
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
    }
}

class shader_includer : public shaderc::CompileOptions::IncluderInterface {
public:
    shader_includer(const char * epilogue, size_t size) : epilogue(epilogue), epilogue_size(size) {}

private:
    const char * epilogue;
    size_t epilogue_size;

    struct include_result : shaderc_include_result {
        std::string name;
    };

    shaderc_include_result * GetInclude(const char * name, shaderc_include_type, const char *, size_t) override {
        auto * result = new include_result{};
        if (epilogue_size && strcmp(name, "epilogue.glsl") == 0) {
            result->content = epilogue;
            result->content_length = epilogue_size;
        } else {
            result->content = ggml_vk_embedded_shader_source(name, &result->content_length);
        }
        if (result->content) {
            result->name = name;
        } else {
            result->content = "shader source not embedded";
            result->content_length = strlen(result->content);
        }
        result->source_name = result->name.c_str();
        result->source_name_length = result->name.size();
        return result;
    }

    void ReleaseInclude(shaderc_include_result * result) override {
        delete static_cast<include_result *>(result);
    }
};

shaderc::SpvCompilationResult compile_variant(size_t size, const char * data, bool optimize, std::string & error,
                                      const char * epilogue, size_t epilogue_size, size_t n_slots) {
    // The generator writes a header line followed by one NAME=VALUE macro per line.
    std::istringstream recipe(std::string(data, size));
    std::string name, filename;
    bool spv16;
    if (!(recipe >> name >> filename >> spv16)) {
        error = "invalid shader recipe";
        return {};
    }
    recipe.ignore(1, '\n');

    size_t source_size;
    const char * source = ggml_vk_embedded_shader_source(filename.c_str(), &source_size);
    if (!source) {
        error = "shader source " + filename + " is not embedded";
        return {};
    }

    static const shaderc::Compiler compiler;
    if (!compiler.IsValid()) {
        error = "Shaderc failed to initialize";
        return {};
    }
    shaderc::CompileOptions options;
    options.SetTargetEnvironment(shaderc_target_env_vulkan, spv16 ? shaderc_env_version_vulkan_1_3 : shaderc_env_version_vulkan_1_2);
    options.SetTargetSpirv(spv16 ? shaderc_spirv_version_1_6 : shaderc_spirv_version_1_5);
    // spirv-opt workarounds for CM1 (#10734), BF16 (#15344), RoPE (#16860), and SPV_VALVE_mixed_float_dot_product.
    if (optimize && name.find("_cm1") == std::string::npos && name.find("bf16") == std::string::npos &&
        name.find("rope") == std::string::npos && name.find("_dot2") == std::string::npos) {
        options.SetOptimizationLevel(shaderc_optimization_level_performance);
    }
#ifdef GGML_VULKAN_SHADER_DEBUG_INFO
    options.SetGenerateDebugInfo();
#endif
    options.SetIncluder(std::make_unique<shader_includer>(epilogue, epilogue_size));
    for (std::string line; std::getline(recipe, line);) {
        size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) {
            error = "invalid macro in shader recipe " + name + ": " + line;
            return {};
        }
        options.AddMacroDefinition(line.substr(0, eq), line.substr(eq + 1));
    }

    std::string fused_source;
    if (epilogue_size) {
        options.AddMacroDefinition("EPILOGUE", "1");
        options.AddMacroDefinition("EPILOGUE_NUM_SLOTS", std::to_string(n_slots));
        // Catch anchors that would silently discard the generated epilogue.
        fused_source.assign(source, source_size);
        fused_source += "\n#ifndef STORE_HOOK_INCLUDED\n#error missing store hook\n#endif\n";
        source = fused_source.data();
        source_size = fused_source.size();
    }

    auto result = compiler.CompileGlslToSpv(source, source_size, shaderc_compute_shader, filename.c_str(), options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
        error = "Shaderc failed to compile " + name + " (" + filename + "): " + result.GetErrorMessage();
        return {};
    }
#ifdef GGML_VULKAN_VALIDATE
    spv_context context = spvContextCreate(spv16 ? SPV_ENV_VULKAN_1_3 : SPV_ENV_VULKAN_1_2);
    spv_diagnostic diagnostic = nullptr;
    if (spvValidateBinary(context, result.cbegin(), result.cend() - result.cbegin(), &diagnostic) != SPV_SUCCESS) {
        error = "SPIR-V validation failed for " + name + ": " + (diagnostic ? diagnostic->error : "no diagnostic");
    }
    spvDiagnosticDestroy(diagnostic);
    spvContextDestroy(context);
    if (!error.empty()) {
        return {};
    }
#endif
    return result;
}

} // namespace

void ggml_vk_compile_shader_variant(size_t size, const char * data, bool optimize, const char * epilogue, size_t epilogue_size, size_t n_slots,
                                    void (*receive)(void *, const uint32_t *, size_t, const char *), void * user) {
    const std::string cache_file = spv_cache_path(size, data, optimize, epilogue, epilogue_size, n_slots);
    std::vector<uint32_t> cached_words;
    if (spv_cache_load(cache_file, cached_words)) {
        receive(user, cached_words.data(), cached_words.size(), nullptr);
        return;
    }
    std::string error;
    auto result = compile_variant(size, data, optimize, error, epilogue, epilogue_size, n_slots);
    if (error.empty()) {
        const size_t count = static_cast<size_t>(result.cend() - result.cbegin());
        spv_cache_save(cache_file, result.cbegin(), count);
        receive(user, result.cbegin(), count, nullptr);
    } else {
        receive(user, nullptr, 0, error.c_str());
    }
}
