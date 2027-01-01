// tests/core/conversation_store_lock_cases.cpp - conversation_store_test cases for the directory and writer locks: a failed queued
// replacement keeping the persisted snapshot, and the directory lock failing closed under an outside holder.
#include "conversation_store_fixture.hpp"
#include "../../src/core/conversation_store_format.hpp"

#include <filesystem>

using namespace basalt::core;

namespace conversation_store_test {
// A queued replacement of a persisted snapshot that fails to write leaves the persisted snapshot alone: put()
// used to remove the previous file at queue time, before the replacement had been written, so any write
// failure after that - a writer-lock timeout included - lost both copies.  The failure here is forced by
// putting a directory where the write's temporary file goes (the same blocker same_name_again uses), and the
// second half holds the writer lock briefly, which a queued write must wait out and then land.
void put_failure_keeps_stored(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids(8192);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation img = image(ids, {});
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.holds(ids, {}, 0));
        const std::vector<std::string> names = files_of(dir, 0);
        CHECK(names.size() == 1);
        if (names.empty()) return;
        const std::string path = dir + "/" + names[0];
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(path, sz) && sz > 0);
        // the replacement cannot be written: its temporary file is a directory
        const std::string blocker = path + "." + std::to_string((long long) basalt::platform::process_id()) + ".tmp";
        CHECK(basalt::platform::make_dirs(blocker));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && basalt::platform::file_size(path, sz) && st.holds(ids, {}, 0));
        SavedConversation got;
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, img.kv));
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::path(std::u8string(blocker.begin(), blocker.end())), ec);
        // a writer lock held briefly: the queued write waits for it and lands
        basalt::platform::FileLock held;
        CHECK(basalt::platform::lock_file(dir + "/.shared/writer", held));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        basalt::platform::unlock_file(held);
        st.flush();
        CHECK(st.stats().files == 1 && st.holds(ids, {}, 0));
    }
    {   // after a restart the snapshot is there as before
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err) && st.stats().files == 1 && st.holds(ids, {}, 0));
    }
    remove_dir(dir);
}

namespace {
// A file whose write time is `age` ago, on the clock list_files gives.
void aged_file(const std::string& path, int64_t age_seconds) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    CHECK(f != nullptr);
    if (f) { std::fputc(1, f); std::fclose(f); }
    std::error_code ec;
    const std::string utf8 = path;
    std::filesystem::last_write_time(std::filesystem::path(std::u8string(utf8.begin(), utf8.end())),
                                     std::filesystem::file_time_type::clock::now() -
                                         std::chrono::seconds(age_seconds),
                                     ec);
    CHECK(!ec);
}
}  // namespace

// The directory lock is fail-closed: a second open while another holder owns .shared/lock reports failure and
// deletes nothing (a two-hour-old .tmp marker survives), and retrying on the same object after the holder lets
// go opens cleanly.  A lock path that cannot be opened at all (a directory in its place) fails promptly, not
// after a contention wait, and .shared itself must be creatable.  clear() under a held directory lock drops
// nothing.
void dir_lock_fail_closed(const std::string& dir, uint64_t id) {
    std::string err;
    // a permanent error: .shared/lock is a directory, so the lock cannot even be opened
    {
        CHECK(basalt::platform::make_dirs(dir + "/.shared/lock"));
        aged_file(dir + "/marker.tmp", 7200);
        Store st;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!st.open(dir, id, 1ull << 30, err));
        const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
        CHECK(waited < 2000);   // a permanent error is prompt, not a contention timeout
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(dir + "/marker.tmp", sz));
        std::error_code ec;
        const std::string shared = dir + "/.shared";
        std::filesystem::remove_all(std::filesystem::path(std::u8string(shared.begin(), shared.end())), ec);
        CHECK(!ec);
        CHECK(st.open(dir, id, 1ull << 30, err));   // the same object retries cleanly
        CHECK(!basalt::platform::file_size(dir + "/marker.tmp", sz));   // and the stale marker is swept now
    }
    remove_dir(dir);
    // .shared that cannot be created: a file in its place
    {
        std::error_code ec;
        const std::string whole = dir;
        std::filesystem::remove_all(std::filesystem::path(std::u8string(whole.begin(), whole.end())), ec);
        CHECK(!ec);
        CHECK(basalt::platform::make_dirs(dir));
        std::FILE* f = basalt::platform::open_file_utf8(dir + "/.shared", "wb");
        CHECK(f != nullptr);
        if (f) std::fclose(f);
        Store st;
        CHECK(!st.open(dir, id, 1ull << 30, err));
        basalt::platform::remove_file(dir + "/.shared");
    }
    remove_dir(dir);
    // contention: an independent holder of .shared/lock
    {
        std::vector<int32_t> ids;
        const SavedConversation x = shaped(kShapes[0], ids);
        {
            Store a;
            CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(x), err));
        }
        aged_file(dir + "/marker.tmp", 7200);
        basalt::platform::FileLock holder;
        CHECK(basalt::platform::lock_file(dir + "/.shared/lock", holder));
        Store st;
        CHECK(!st.open(dir, id, 1ull << 30, err));   // bounded wait, then failure - not a success unlocked
        CHECK(!st.enabled());
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(dir + "/marker.tmp", sz));   // the marker survives
        basalt::platform::unlock_file(holder);
        CHECK(st.open(dir, id, 1ull << 30, err));   // retry on the same object
        CHECK(st.stats().files == 1 && !basalt::platform::file_size(dir + "/marker.tmp", sz));
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, 0);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, x.kv));
        // clear() under a held directory lock drops nothing; after release it drops the conversation
        CHECK(basalt::platform::lock_file(dir + "/.shared/lock", holder));
        CHECK(st.clear().conversations == 0 && st.stats().files == 1);
        basalt::platform::unlock_file(holder);
        CHECK(st.clear().conversations == 1 && st.stats().files == 0);
    }
    remove_dir(dir);
}
// A lock file turned permanently un-lockable after the store opened: the background writer must fail the job
// promptly rather than spin a core (writer lock) or park forever (directory lock), and the stored conversation
// must survive the failed write. Removing the blocker lets the next write land. (giveen's second report.)
void permanent_blockers_after_open(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids(8192);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation img = image(ids, {});
    const auto stored = [&](Store& st) {
        CHECK(st.stats().files == 1 && st.holds(ids, {}, 0));
        SavedConversation got;
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, img.kv));
    };
    // the writer lock: .shared/writer replaced by a directory once a job is queued
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        stored(st);
        CHECK(basalt::platform::remove_file(dir + "/.shared/writer"));
        CHECK(basalt::platform::make_dirs(dir + "/.shared/writer"));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        const auto t0 = std::chrono::steady_clock::now();
        st.flush();   // the job fails at once; a busy-wait or park would hold flush far past the bound below
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 2000);
        stored(st);
        const std::string writer_path = dir + "/.shared/writer";
        const std::u8string writer_u8(writer_path.begin(), writer_path.end());
        std::error_code ec;
        const bool removed = std::filesystem::remove(std::filesystem::path(writer_u8), ec);
        CHECK(removed && !ec);
        CHECK(st.enabled());   // the store stays usable: only the job failed
        // a distinguishable snapshot: a different conversation proves the recovery write actually landed
        SavedConversation fresh = img;
        fresh.live.ids[0] ^= 0x5eed;   // a plain-vector copy: a distinct conversation, same shape
        CHECK(st.put(SavedConversation(fresh), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 2 && st.holds(fresh.live.ids, {}, 0));
    }
    remove_dir(dir);
    // the directory lock: .shared/lock unlinked and replaced by a directory after the store opened
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        stored(st);
        CHECK(basalt::platform::remove_file(dir + "/.shared/lock"));
        CHECK(basalt::platform::make_dirs(dir + "/.shared/lock"));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        const auto t0 = std::chrono::steady_clock::now();
        st.flush();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 2000);
        stored(st);   // the old snapshot is still there, readable
    }
    remove_dir(dir);
}

// Indexing a conversation another process placed leaves the loads' read buffers alone: the writer thread indexes while
// the serving thread may be loading, and a load checks a piece's hash in its buffer before it copies the piece out.
void index_leaves_the_loads_buffers(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids(8192), other(8192), mine(4096);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3), other[i] = (int32_t) (i * 5 + 1);
    for (size_t i = 0; i < mine.size(); ++i) mine[i] = (int32_t) (i * 3 + 2);
    {
        Store a, b;
        CHECK(b.open(dir, id, 1ull << 30, err) && b.put(image(ids, {}), 1ull << 30));
        b.flush();
        CHECK(a.open(dir, id, 1ull << 30, err) && a.holds(ids, {}, 0));
        CHECK(b.put(image(other, {}), 1ull << 30));
        b.flush();
        CHECK(a.put(image(mine, {}), 1ull << 30));   // its write looks at what the other store placed
        a.flush();
        CHECK(a.holds(other, {}, 0));
        CHECK(ConversationStoreFixture::read_buffers(a) == 0);   // no load has run
        const std::vector<int32_t> p = prompt_at(other, other.size());
        SavedConversation got;
        CHECK(a.load(a.best(p.data(), p.size(), {}, 0), got, err));
        CHECK(ConversationStoreFixture::read_buffers(a) > 0);
    }
    remove_dir(dir);
}

// End-to-end load prefix-key verification with multiple images at block edges and interior positions,
// unsorted checkpoint lengths (including block boundary, live < block edge, and root), and non-zero adapter.
void streaming_prefix_key_load_cases(const std::string& dir, uint64_t id) {
    remove_dir(dir);
    constexpr uint64_t kAdapter = 0x123456789abcdef1ull;
    std::vector<int32_t> mids(14000);   // > 9000 + kLiveSlack (4096) so the live tail is stored too
    for (size_t i = 0; i < mids.size(); ++i) mids[i] = (int32_t) (i * 17 + 13);
    const std::vector<ConversationImageKey> mimgs = {
        {0, 0x101ull}, {512, 0x202ull}, {4095, 0x303ull}, {4096, 0x404ull}, {4096, 0x505ull},
        {5000, 0x606ull}, {8192, 0x707ull}, {12287, 0x808ull}, {13999, 0x909ull},
    };
    auto imgs_under = [&](size_t len) {
        std::vector<ConversationImageKey> out;
        for (const auto& k : mimgs)
            if (k.start < (int64_t) len) out.push_back(k);
        return out;
    };
    SavedConversation msrc = image(mids, {});
    msrc.adapter = kAdapter;
    msrc.live.imgs = mimgs;
    // Intentionally unsorted checkpoint order covering root, block edge, just-below-block-edge, and tail.
    for (const auto& [len, src_kind] : std::vector<std::pair<size_t, Src>>{
             {9000, Src::kTurnEnd}, {4095, Src::kPeriodic}, {1000, Src::kRoot},
             {4096, Src::kTurnEnd}, {8192, Src::kPeriodic}}) {
        msrc.checkpoints.push_back(state(mids, len));
        msrc.checkpoints.back().imgs = imgs_under(len);
        msrc.checkpoints.back().source = src_kind;
    }
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(msrc), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    {
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        // Wrong adapter never matches.
        std::vector<int32_t> p = mids;
        p.push_back(-3);
        CHECK(st.best(p.data(), p.size(), mimgs, 0).tokens == 0);
        // Full live load (cut.live < 0, cut.root >= 0, all blocks + tail).
        const auto m_live = st.best(p.data(), p.size(), mimgs, kAdapter);
        CHECK(m_live.tokens == 14000);
        SavedConversation g_live;
        CHECK(st.load(m_live, g_live, err));
        CHECK(g_live.adapter == kAdapter && g_live.live.imgs == mimgs && same_state(g_live.live, msrc.live));
        CHECK(g_live.checkpoints.size() == 1 && g_live.checkpoints[0].ids.size() == 1000 &&
              g_live.checkpoints[0].imgs == imgs_under(1000));
        // Cuts at 4095 (block 0 extends past P), 4096 (exact block edge), 8192 (block edge), 9000 (mid-tail),
        // and 1000 (cut.root < 0, cut.live == root).
        for (const auto& [cut_at, ck_idx] : std::vector<std::pair<int64_t, size_t>>{
                 {4095, 1}, {4096, 3}, {8192, 4}, {9000, 0}, {1000, 2}}) {
            std::vector<int32_t> pc(mids.begin(), mids.begin() + (size_t) cut_at);
            pc.push_back(-3);
            const auto mc = st.best(pc.data(), pc.size(), mimgs, kAdapter);
            CHECK(mc.tokens == cut_at);
            SavedConversation gc;
            CHECK(st.load(mc, gc, err));
            CHECK(gc.adapter == kAdapter && gc.live.ids.size() == (size_t) cut_at &&
                  gc.live.imgs == imgs_under((size_t) cut_at) && same_state(gc.live, msrc.checkpoints[ck_idx]));
        }
    }
    remove_dir(dir);
}
}  // namespace conversation_store_test
