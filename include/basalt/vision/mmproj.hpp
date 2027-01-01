// basalt/vision/mmproj.hpp - the vision projector file (GGUF, architecture "clip"): hyper-parameters and tensors.
//
// Opened read-only and mapped; tensor data stays in the mapping.  Only the layout the Qwen3-VL style encoder uses
// is checked, and a file that does not match is refused with the reason.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::vision {

struct TensorRef {
    std::string name;
    uint32_t type = 0;               ///< ggml type id: 0 F32, 1 F16, 30 BF16
    std::vector<int64_t> ne;         ///< ggml order: ne[0] is the contiguous axis
    const void* data = nullptr;      ///< non-null in eager `open()` mode; null in `open_streaming()` mode
    uint64_t file_offset = 0;        ///< byte offset inside the opened FileRange
    size_t bytes = 0;
    int64_t elems() const { int64_t n = 1; for (int64_t d : ne) n *= d; return n; }
};

struct Hparams {
    int image_size = 0, patch = 0, embd = 0, ffn = 0, layers = 0, heads = 0, merge = 0, proj = 0;
    int min_pixels = 0;   ///< smallest input area in pixels, when the file states one
    float eps = 0.f;
    float rope_theta = 0.f;   ///< the rotary base, when the file states one (clip.vision.rope.freq_base)
    float mean[3] = {0, 0, 0}, std[3] = {1, 1, 1};
};

class Mmproj {
public:
    Mmproj() = default;
    ~Mmproj();
    Mmproj(const Mmproj&) = delete;
    Mmproj& operator=(const Mmproj&) = delete;

    /// Reads the projector GGUF at `range` in place (a whole file, or the `vision/mmproj` section of a .basalt; mapped
    /// when the file system refuses unbuffered reads), parses the header and checks it is the `projector` type.  False
    /// with `err` otherwise.
    bool open(const core::FileRange& range, std::string& err, const char* projector = "qwen3vl_merger");

    /// Opens the projector GGUF in bounded-chunk streaming mode: parses only the GGUF header into RAM and streams
    /// individual tensors via `read_tensor()` through a single <= `chunk_bytes` unbuffered bounce buffer, avoiding a
    /// duplicate full-projector host heap allocation when staging directly into GPU/pinned buffers.
    bool open_streaming(const core::FileRange& range, std::string& err, const char* projector = "qwen3vl_merger",
                        size_t chunk_bytes = core::ChunkedRangeReader::kDefaultChunk);

    /// Copies tensor `t`'s bytes into `dst` (memcpy in eager mode, bounded chunk read in streaming mode).
    bool read_tensor(const TensorRef& t, void* dst, std::string& err) const;

    /// True when opened via `open_streaming()` (tensors read on demand; `TensorRef::data` is null).
    bool streaming() const { return stream_reader_ != nullptr && map_ == nullptr; }

    /// Drops the file's bytes: tensor pointers are invalid afterwards, hp() stays.  For callers that copied the weights.
    void release();

    const Hparams& hp() const { return hp_; }
    /// The `projector` the file was opened as (the name its model asked for).
    const std::string& projector() const { return projector_; }
    /// A tensor by name; null when absent.
    const TensorRef* find(const std::string& name) const;
    /// A required tensor of the given type and element count (ne product); null with `err` set otherwise.
    const TensorRef* need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const;

private:
    bool parse_header(const uint8_t* base, size_t avail_bytes, size_t total_size, const std::string& path,
                      const char* projector, bool bind_data_ptrs, std::string& err, bool& need_more);

    void* map_ = nullptr;
    platform::MappedFile mapping_;   ///< the file's view, when `map_` is one
    bool mapped_ = false;   ///< `map_` is a file mapping (else allocated memory the file was read into)
    std::shared_ptr<const std::vector<uint8_t>> held_;          ///< keeps `range.held` alive in eager `open()` mode
    std::unique_ptr<core::ChunkedRangeReader> stream_reader_;   ///< bounded-chunk backing in `open_streaming()` mode
    size_t size_ = 0;
    Hparams hp_;
    std::string projector_;
    std::map<std::string, TensorRef> tensors_;
};

}  // namespace basalt::vision
