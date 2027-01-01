// tests/vision/mmproj_streaming_test.cpp - host CPU unit tests for bounded-chunk unbuffered section streaming
// (`ChunkedRangeReader`) and streaming vision projector loading (`Mmproj::open_streaming` + `read_tensor`).
#include "basalt/core/model_file.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/vision/mmproj.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

template <class T>
void push_pod(std::vector<uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

void push_str(std::vector<uint8_t>& out, const std::string& s) {
    const uint64_t n = s.size();
    push_pod(out, n);
    out.insert(out.end(), s.begin(), s.end());
}

void push_kv_str(std::vector<uint8_t>& out, const std::string& k, const std::string& v) {
    push_str(out, k);
    push_pod(out, uint32_t{8});
    push_str(out, v);
}

void push_kv_u32(std::vector<uint8_t>& out, const std::string& k, uint32_t v) {
    push_str(out, k);
    push_pod(out, uint32_t{4});
    push_pod(out, v);
}

void push_kv_f32(std::vector<uint8_t>& out, const std::string& k, float v) {
    push_str(out, k);
    push_pod(out, uint32_t{6});
    push_pod(out, v);
}

void push_kv_f32_arr(std::vector<uint8_t>& out, const std::string& k, const std::vector<float>& vals) {
    push_str(out, k);
    push_pod(out, uint32_t{9});
    push_pod(out, uint32_t{6});
    push_pod(out, uint64_t{vals.size()});
    for (float f : vals) push_pod(out, f);
}

/// Builds a synthetic valid GGUF v3 clip projector blob with deterministic F32 and BF16 tensors and optional
/// extra metadata blob (`pad_kv_bytes`) to exercise streaming header growth past the initial 256 KiB header read.
std::vector<uint8_t> build_synthetic_mmproj(size_t pad_kv_bytes,
                                            std::vector<float>& out_f32,
                                            std::vector<uint16_t>& out_bf16) {
    out_f32.resize(6144);   // 24 KiB (> 4 KiB chunk size -> forces multi-chunk read)
    for (size_t i = 0; i < out_f32.size(); ++i) out_f32[i] = static_cast<float>(i) * 0.125f - 17.5f;
    out_bf16.resize(12288);   // 24 KiB (> 4 KiB chunk size -> forces multi-chunk read)
    for (size_t i = 0; i < out_bf16.size(); ++i) out_bf16[i] = static_cast<uint16_t>((i * 257u + 19u) & 0xffffu);

    std::vector<uint8_t> buf;
    push_pod(buf, uint32_t{0x46554747u});   // "GGUF"
    push_pod(buf, uint32_t{3});             // version 3
    push_pod(buf, uint64_t{2});             // n_tensors
    const uint64_t n_kv = pad_kv_bytes > 0 ? 15u : 14u;
    push_pod(buf, n_kv);

    push_kv_str(buf, "general.architecture", "clip");
    push_kv_str(buf, "clip.projector_type", "qwen3vl_merger");
    push_kv_u32(buf, "general.alignment", 64);
    push_kv_u32(buf, "clip.vision.image_size", 512);
    push_kv_u32(buf, "clip.vision.patch_size", 16);
    push_kv_u32(buf, "clip.vision.embedding_length", 64);
    push_kv_u32(buf, "clip.vision.feed_forward_length", 128);
    push_kv_u32(buf, "clip.vision.block_count", 2);
    push_kv_u32(buf, "clip.vision.attention.head_count", 4);
    push_kv_u32(buf, "clip.vision.spatial_merge_size", 2);
    push_kv_u32(buf, "clip.vision.projection_dim", 128);
    push_kv_f32(buf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    push_kv_f32_arr(buf, "clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    push_kv_f32_arr(buf, "clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    if (pad_kv_bytes > 0) {
        push_kv_str(buf, "test.padding", std::string(pad_kv_bytes, 'P'));
    }

    const uint64_t f32_bytes = out_f32.size() * sizeof(float);
    const uint64_t bf16_off = (f32_bytes + 63u) & ~uint64_t{63};
    const uint64_t bf16_bytes = out_bf16.size() * sizeof(uint16_t);

    // Tensor 0: F32 [64, 96]
    push_str(buf, "v.patch_embd.weight");
    push_pod(buf, uint32_t{2});
    push_pod(buf, uint64_t{64});
    push_pod(buf, uint64_t{96});
    push_pod(buf, uint32_t{0});   // F32
    push_pod(buf, uint64_t{0});   // offset 0

    // Tensor 1: BF16 [128, 96]
    push_str(buf, "v.blk.0.attn_out.weight");
    push_pod(buf, uint32_t{2});
    push_pod(buf, uint64_t{128});
    push_pod(buf, uint64_t{96});
    push_pod(buf, uint32_t{30});   // BF16
    push_pod(buf, bf16_off);

    // Align to 64 bytes and append tensor payloads.
    const size_t data0 = (buf.size() + 63u) & ~size_t{63};
    buf.resize(data0 + (size_t) bf16_off + (size_t) bf16_bytes, 0);
    std::memcpy(buf.data() + data0, out_f32.data(), (size_t) f32_bytes);
    std::memcpy(buf.data() + data0 + (size_t) bf16_off, out_bf16.data(), (size_t) bf16_bytes);
    return buf;
}

void test_chunked_range_reader(const std::filesystem::path& dir) {
    using basalt::core::ChunkedRangeReader;
    using basalt::core::FileRange;

    constexpr size_t kTotal = 96u * 1024u + 333u;   // deliberately unaligned total size
    std::vector<uint8_t> data(kTotal);
    for (size_t i = 0; i < kTotal; ++i) data[i] = static_cast<uint8_t>((i * 197u + (i >> 6) * 13u + 5u) & 0xffu);

    const std::filesystem::path p = dir / "chunked_range.bin";
    {
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
    }

    // 1. Sub-range at unaligned offset with 8 KiB chunk size: multi-chunk stream + read_into parity.
    constexpr uint64_t kSubOff = 4096u + 137u;
    constexpr uint64_t kSubLen = 50000u;
    FileRange r(p.string(), kSubOff, kSubLen);
    ChunkedRangeReader reader(r, /*chunk_bytes=*/8192u);
    std::vector<uint8_t> streamed;
    size_t chunks = 0;
    size_t max_chunk = 0;
    std::string err;
    const bool ok = reader.stream(0, kSubLen, [&](const uint8_t* ptr, size_t len) {
        ++chunks;
        if (len > max_chunk) max_chunk = len;
        streamed.insert(streamed.end(), ptr, ptr + len);
        return true;
    }, err);
    check(ok && err.empty() && chunks == 7 && max_chunk <= 8192u && streamed.size() == kSubLen &&
              std::memcmp(streamed.data(), data.data() + kSubOff, (size_t) kSubLen) == 0,
          "ChunkedRangeReader: unaligned sub-range streams bit-exact in bounded <= 8 KiB chunks");

    // 2. read_into at unaligned interior offset crossing multiple chunk boundaries.
    std::vector<uint8_t> sub(19999u);
    check(reader.read_into(12345u, sub.data(), sub.size(), err) &&
              std::memcmp(sub.data(), data.data() + kSubOff + 12345u, sub.size()) == 0,
          "ChunkedRangeReader: read_into at interior unaligned offset is 100% bit-exact");

    // 3. Out-of-bounds and uint64 overflow rejection.
    uint8_t dummy[16]{};
    check(!reader.read_into(kSubLen - 4, dummy, 8, err) && !err.empty(),
          "ChunkedRangeReader: rejects read past section end");
    FileRange ov(p.string(), UINT64_MAX - 10u, 0);
    ChunkedRangeReader ov_reader(ov, 4096u);
    check(!ov_reader.read_into(20u, dummy, 4, err) && !err.empty(),
          "ChunkedRangeReader: rejects uint64 offset overflow");

    // 4. Held in-memory FileRange streams with zero file I/O.
    FileRange held("memory");
    held.held = std::make_shared<std::vector<uint8_t>>(data.begin() + 1000, data.begin() + 25000);
    ChunkedRangeReader held_reader(held, 4096u);
    std::vector<uint8_t> held_out(24000u);
    check(held_reader.read_into(0, held_out.data(), held_out.size(), err) &&
              std::memcmp(held_out.data(), data.data() + 1000, held_out.size()) == 0,
          "ChunkedRangeReader: held FileRange streams bit-exact across chunk boundaries");
    reader.close();
}

void test_mmproj_streaming_parity(const std::filesystem::path& dir) {
    using basalt::core::FileRange;
    using basalt::vision::Mmproj;

    for (size_t pad : {size_t{0}, size_t{300u << 10}}) {   // standard header AND > 256 KiB header growth
        std::vector<float> ref_f32;
        std::vector<uint16_t> ref_bf16;
        const std::vector<uint8_t> blob = build_synthetic_mmproj(pad, ref_f32, ref_bf16);

        // Place GGUF at a 4 KiB-aligned section offset inside a larger synthetic pack file.
        const std::filesystem::path p = dir / (pad == 0 ? "mmproj_pack.bin" : "mmproj_large_hdr.bin");
        constexpr uint64_t kSecOff = 8192u;
        {
            std::vector<uint8_t> file((size_t) kSecOff + blob.size() + 4096u, 0xCC);
            std::memcpy(file.data() + kSecOff, blob.data(), blob.size());
            std::ofstream f(p, std::ios::binary);
            f.write(reinterpret_cast<const char*>(file.data()), (std::streamsize) file.size());
        }

        const FileRange range(p.string(), kSecOff, blob.size());
        Mmproj eager, stream;
        std::string err1, err2;
        const bool ok_e = eager.open(range, err1, "qwen3vl_merger");
        const bool ok_s = stream.open_streaming(range, err2, "qwen3vl_merger", /*chunk_bytes=*/4096u);
        const std::string tag = pad == 0 ? "standard" : "300KiB-header";
        check(ok_e && ok_s && !eager.streaming() && stream.streaming(),
              "Mmproj (" + tag + "): both eager open() and open_streaming() succeed with exact mode flags");
        if (!ok_e || !ok_s) continue;

        check(eager.hp().embd == stream.hp().embd && eager.hp().layers == stream.hp().layers &&
                  eager.hp().proj == stream.hp().proj && eager.hp().patch == stream.hp().patch,
              "Mmproj (" + tag + "): parsed hyperparameters match identically");

        const auto* te0 = eager.need("v.patch_embd.weight", 0, (int64_t) ref_f32.size(), err1);
        const auto* ts0 = stream.need("v.patch_embd.weight", 0, (int64_t) ref_f32.size(), err2);
        const auto* te1 = eager.need("v.blk.0.attn_out.weight", 30, (int64_t) ref_bf16.size(), err1);
        const auto* ts1 = stream.need("v.blk.0.attn_out.weight", 30, (int64_t) ref_bf16.size(), err2);
        check(te0 && ts0 && te1 && ts1 && te0->data != nullptr && ts0->data == nullptr && ts1->data == nullptr,
              "Mmproj (" + tag + "): streaming mode keeps TensorRef::data null (zero full-file host buffer)");

        std::vector<float> got_e0(ref_f32.size()), got_s0(ref_f32.size());
        std::vector<uint16_t> got_e1(ref_bf16.size()), got_s1(ref_bf16.size());
        check(eager.read_tensor(*te0, got_e0.data(), err1) && stream.read_tensor(*ts0, got_s0.data(), err2) &&
                  eager.read_tensor(*te1, got_e1.data(), err1) && stream.read_tensor(*ts1, got_s1.data(), err2) &&
                  got_e0 == ref_f32 && got_s0 == ref_f32 && got_e1 == ref_bf16 && got_s1 == ref_bf16,
              "Mmproj (" + tag + "): read_tensor() bit-exact across 4 KiB streaming chunks vs eager open()");

        const basalt::vision::TensorRef saved = *ts0;
        stream.release();
        check(!stream.streaming() && stream.find("v.patch_embd.weight") == nullptr &&
                  !stream.read_tensor(saved, got_s0.data(), err2),
              "Mmproj (" + tag + "): release() tears down streaming reader cleanly");
    }

    // Eager FileRange::held lifetime regression: destroying the originating FileRange and caller shared_ptr
    // must NOT leave Mmproj::TensorRef::data dangling before release().
    {
        std::vector<float> ref_f32;
        std::vector<uint16_t> ref_bf16;
        auto held_bytes = std::make_shared<std::vector<uint8_t>>(build_synthetic_mmproj(0, ref_f32, ref_bf16));
        basalt::vision::Mmproj eager_held;
        std::string err;
        {
            basalt::core::FileRange r("<in-memory-mmproj>", 0, held_bytes->size());
            r.held = held_bytes;
            check(eager_held.open(r, err), "Mmproj (held lifetime): eager open() succeeds");
        }
        held_bytes.reset();   // drop caller ownership; Mmproj must still keep backing alive
        const auto* t0 = eager_held.need("v.patch_embd.weight", 0, (int64_t) ref_f32.size(), err);
        const auto* t1 = eager_held.need("v.blk.0.attn_out.weight", 30, (int64_t) ref_bf16.size(), err);
        std::vector<float> got_f32(ref_f32.size());
        std::vector<uint16_t> got_bf16(ref_bf16.size());
        check(t0 && t1 && t0->data != nullptr && t1->data != nullptr &&
                  eager_held.read_tensor(*t0, got_f32.data(), err) &&
                  eager_held.read_tensor(*t1, got_bf16.data(), err) &&
                  got_f32 == ref_f32 && got_bf16 == ref_bf16,
              "Mmproj (held lifetime): tensors stay valid after originating FileRange destruction");
        eager_held.release();
    }

    // ChunkedRangeReader extreme chunk_bytes boundary safety (SIZE_MAX / SIZE_MAX - 4096 / 0 / 1 must clamp cleanly).
    {
        auto buf = std::make_shared<std::vector<uint8_t>>(12288u);
        for (size_t i = 0; i < buf->size(); ++i) (*buf)[i] = (uint8_t) ((i * 31u + 7u) & 0xffu);
        const std::string p = (dir / "boundary_chunk.bin").string();
        {
            std::ofstream os(p, std::ios::binary | std::ios::trunc);
            os.write(reinterpret_cast<const char*>(buf->data()), (std::streamsize) buf->size());
        }
        for (size_t req : {size_t(0), size_t(1), std::numeric_limits<size_t>::max() - 4096u,
                           std::numeric_limits<size_t>::max()}) {
            basalt::core::ChunkedRangeReader r(basalt::core::FileRange(p), req);
            std::vector<uint8_t> out(buf->size(), 0);
            std::string err;
            const bool ok = r.chunk_bytes() >= 4096u &&
                            r.chunk_bytes() <= basalt::core::ChunkedRangeReader::kMaxChunk &&
                            r.read_into(0, out.data(), out.size(), err) && out == *buf;
            check(ok, "ChunkedRangeReader: extreme chunk_bytes clamps safely without bounce overflow");
        }
    }
}

struct UniqueTempDir {
    std::filesystem::path path;
    bool created = false;
    UniqueTempDir() {
        static std::atomic<uint64_t> seq{0};
        const auto base = std::filesystem::temp_directory_path();
        const int64_t pid = basalt::platform::process_id();
        for (int attempt = 0; attempt < 128; ++attempt) {
            const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
            auto cand = base / ("basalt_mmproj_stream_test_" + std::to_string(pid) + "_" + std::to_string(n));
            std::error_code ec;
            if (std::filesystem::create_directory(cand, ec) && !ec) {
                path = std::move(cand);
                created = true;
                return;
            }
        }
    }
    ~UniqueTempDir() {
        if (created && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

}  // namespace

int main() {
    UniqueTempDir tmp;
    check(tmp.created, "test harness: create unique scratch directory");
    if (tmp.created) {
        test_chunked_range_reader(tmp.path);
        test_mmproj_streaming_parity(tmp.path);
    }
    std::printf("%s\n", g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
