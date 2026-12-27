#ifndef NEURAL_SYSTEMS_RUNTIME_HPP
#define NEURAL_SYSTEMS_RUNTIME_HPP

// C++17 ownership adapter over the native C ABI. No C++ compute backend.
// Each owner is move-only, externally synchronized and must not be accessed
// from multiple threads concurrently, including move, close and destruction.
// Separate sessions are independent; callers coordinate shared host resources.
#include "neural_systems.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace neural_systems {

class Error : public std::runtime_error {
public:
    Error(int32_t status, std::string message)
        : std::runtime_error(std::move(message)), status_(status) {}
    int32_t status() const noexcept { return status_; }

private:
    int32_t status_;
};

inline std::string version() {
    const auto* v = ns_version();
    if (!v) throw std::runtime_error("native version pointer is null");
    return v;
}

namespace detail {

inline void check(int32_t status) {
    if (status != NS_OK) {
        // Copy the thread-local diagnostic before another ABI call can invalidate it.
        const char* message = ns_last_error();
        throw Error(status, message ? message : "native error without a diagnostic");
    }
}

template<class T, void (*Free)(T*)>
struct Deleter {
    void operator()(T* handle) const noexcept {
        if (handle) Free(handle);
    }
};

template<class T, void (*Free)(T*)>
using Owner = std::unique_ptr<T, Deleter<T, Free>>;

template<class T, void (*Free)(T*)>
inline Owner<T, Free> take_result(int32_t status, T* fresh) {
    // Capture the diagnostic and adopt the newly returned handle only. The ABI
    // promises null on failure; RAII also cleans up if a future version errs.
    Owner<T, Free> owner(fresh);
    check(status);
    if (!owner) throw std::runtime_error("native success returned a null handle");
    return owner;
}

inline std::string c_string(std::string_view text, const char* label, std::size_t limit) {
    if (text.size() > limit || text.find('\0') != std::string_view::npos)
        throw std::invalid_argument(std::string(label) + " is oversized or contains NUL");
    // Encoding is intentionally checked by the real UTF-8 ABI, not a byte heuristic.
    return std::string(text);
}

template<class T, class D>
inline T* require_open(const std::unique_ptr<T, D>& owner, const char* label) {
    if (!owner) throw std::logic_error(std::string(label) + " is closed or moved-from");
    return owner.get();
}

} // namespace detail

struct Generation {
    std::size_t max_tokens = 32;
    float temperature = 0.0f;
};

class Session;
class Model;

class Text {
public:
    Text(Text&&) noexcept = default;
    Text& operator=(Text&&) noexcept = default;
    Text(const Text&) = delete;
    Text& operator=(const Text&) = delete;
    ~Text() = default;

    bool is_open() const noexcept { return static_cast<bool>(owner_); }
    void close() noexcept { owner_.reset(); }

    // Always return an owning UTF-8 byte string: embedded NUL is preserved.
    // No borrowed view can dangle when the result is closed or moved.
    std::string bytes() const {
        std::size_t len = 0;
        const auto* data = ns_text_data(detail::require_open(owner_, "Text"), &len);
        if (!len) return {};
        if (!data) throw std::runtime_error("native nonempty text returned null data");
        return std::string(reinterpret_cast<const char*>(data), len);
    }

private:
    friend class Session;
    using Owner = detail::Owner<NsText, ns_text_free>;
    explicit Text(Owner owner) noexcept : owner_(std::move(owner)) {}
    Owner owner_;
};

class Session {
public:
    Session(Session&&) noexcept = default;
    Session& operator=(Session&&) noexcept = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() = default;

    bool is_open() const noexcept { return static_cast<bool>(owner_); }
    void close() noexcept { owner_.reset(); }

    void reset() {
        detail::check(ns_session_reset(detail::require_open(owner_, "Session")));
    }

    Text generate(std::string_view prompt, const Generation& options = {}) {
        auto* session = detail::require_open(owner_, "Session");
        if (!options.max_tokens || options.max_tokens > 1024 ||
            !std::isfinite(options.temperature) || options.temperature < 0.f ||
            options.temperature > 2.f)
            throw std::invalid_argument("max_tokens must be 1..1024 and temperature finite 0..2");
        const auto c_prompt = detail::c_string(prompt, "prompt", 65536);
        NsText* raw = nullptr;
        const int32_t status = ns_session_generate_text(
            session, c_prompt.c_str(), options.max_tokens, options.temperature, &raw);
        return Text(detail::take_result<NsText, ns_text_free>(status, raw));
    }

private:
    friend class Model;
    using Owner = detail::Owner<NsSession, ns_session_free>;
    explicit Session(Owner owner) noexcept : owner_(std::move(owner)) {}
    Owner owner_;
};

class Model {
public:
    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() = default;

    // An empty tokenizer path requests the existing native tokenizer-discovery
    // behavior. Callers should otherwise use explicit paths to trusted local files.
    static Model load(std::string_view weights,
                      std::string_view tokenizer = {},
                      std::size_t threads = 1) {
        if (!threads || threads > 8)
            throw std::invalid_argument("threads must be 1..8");
        if (weights.empty()) throw std::invalid_argument("weights path is empty");
        const auto c_weights = detail::c_string(weights, "weights path", 65536);
        const auto c_tokenizer = detail::c_string(tokenizer, "tokenizer path", 65536);
        NsModel* raw = nullptr;
        const int32_t status = ns_model_load(c_weights.c_str(),
            tokenizer.empty() ? nullptr : c_tokenizer.c_str(), threads, &raw);
        return Model(detail::take_result<NsModel, ns_model_free>(status, raw));
    }

    bool is_open() const noexcept { return static_cast<bool>(owner_); }
    void close() noexcept { owner_.reset(); }

    Session session() const {
        const auto* model = detail::require_open(owner_, "Model");
        NsSession* raw = nullptr;
        const int32_t status = ns_session_create(model, &raw);
        return Session(detail::take_result<NsSession, ns_session_free>(status, raw));
    }

private:
    using Owner = detail::Owner<NsModel, ns_model_free>;
    explicit Model(Owner owner) noexcept : owner_(std::move(owner)) {}
    Owner owner_;
};

} // namespace neural_systems

#endif // NEURAL_SYSTEMS_RUNTIME_HPP
