// win_compat.hpp (Scream-1070's Windows port): the engine's small POSIX surface, and its Windows equivalent.
// The split engine was built and run on Linux (Scream-P100 d3afabd); this header lets the same sources build on
// Windows with MSVC (nvcc's host compiler there) without changing what they do on Linux — every fnx_* here is the
// POSIX call it stands for, or a documented no-op where Windows has no equivalent. The Windows implementations
// live in win_compat.cpp; on POSIX everything here is inline and is the call it stands for.
//
//   files      fnx_open / fnx_open_direct / fnx_close / fnx_fstat / fnx_fstat_file / fnx_pread
//              (an int fd on POSIX, a HANDLE as intptr_t on Windows; fnx_file_ok / fnx_file_bad())
//   mappings   fnx_map_file (a read-only mapping of a whole file: CreateFileMapping + MapViewOfFile there, mmap
//              here), fnx_unmap
//   anonymous  fnx_alloc_anon / fnx_free_anon (MAP_PRIVATE|MAP_ANONYMOUS there, VirtualAlloc here)
//   aligned    fnx_memalign / fnx_aligned_free (posix_memalign there; the Stager's group buffers — free them with
//              fnx_aligned_free, never std::free, on Windows)
//   hints      fnx_madvise_willneed / _nohugepage / _dontneed / _random, fnx_fadvise_dontneed, fnx_mincore,
//              fnx_ioprio_idle, fnx_heap_trim — Windows has no page-cache hints or I/O priority classes, so the
//              dontneed call reports nothing freed and the rest do nothing (the system cache reclaims on its own);
//              fnx_mincore answers "not cached" so the Stager reads every piece through a plain (cached) handle
//   O_DIRECT   Windows has no O_DIRECT the Stager can use (its tail reads are not sector-sized), so
//              fnx_open_direct always refuses there and the engine reads through the page cache, as it does on a
//              file system that refuses O_DIRECT (the same bytes; the loader's own copies keep the working set)
//   GNU-isms   the __builtin_* fallbacks MSVC lacks (expect, FILE, LINE, mul/add overflow)
//
// What is NOT here: NUMA (numa_ring.hpp stubs itself; desktops have one node), CPU affinity (the card threads are
// not pinned on Windows — cpu_experts.cpp skips it, engine_common.cu's pin_to_card and p100_dma.cuh's dma_pin
// return early), sysfs's BAR1/IOMMU checks (the build's FNX_HOSTRING=1 already excludes them).
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <io.h>   // _fileno, _get_osfhandle
#include <malloc.h>   // _aligned_malloc / _aligned_free

// the SDK does not define this; MinGW's <sys/types.h> guard, kept so a header that did define it wins
#ifndef _SSIZE_T_DEFINED
typedef long long ssize_t;
#define _SSIZE_T_DEFINED 1
#endif

// ---- GNU builtins MSVC does not have
#ifndef __builtin_expect
#define __builtin_expect(exp, c) (exp)
#endif
#ifndef __builtin_FILE
#define __builtin_FILE() __FILE__
#endif
#ifndef __builtin_LINE
#define __builtin_LINE() __LINE__
#endif

namespace fnx {

// the checked arithmetic gguf.cpp's load does with GCC's overflow builtins (all its operands are uint64_t)
inline bool fnx_mul_overflow_u64(uint64_t a, uint64_t b, uint64_t* res) {
    *res = a * b;
    return b != 0 && *res / b != a;
}
inline bool fnx_add_overflow_u64(uint64_t a, uint64_t b, uint64_t* res) {
    *res = a + b;
    return *res < a;
}

// ---- files: an int fd on POSIX, a HANDLE (as intptr_t, INVALID_HANDLE_VALUE when bad) on Windows
using fnx_file = intptr_t;
inline fnx_file fnx_file_bad() { return (intptr_t) INVALID_HANDLE_VALUE; }
inline bool fnx_file_ok(fnx_file f) { return f != (intptr_t) INVALID_HANDLE_VALUE; }

struct fnx_stat {
    unsigned long long size = 0;
};

// read-only open; an invalid handle when it cannot (errno as POSIX sets it; on Windows ENOENT or EIO)
fnx_file fnx_open(const std::string& path);
// open for O_DIRECT reads — on Windows it always refuses (returns false, an invalid handle in f): the engine's
// tail reads are not sector-sized, so there the Stager reads through the page cache instead. Throws on a real
// error other than a refusal (POSIX: anything but EINVAL), as the Stager's open did.
bool fnx_open_direct(const std::string& path, fnx_file& f);
void fnx_close(fnx_file f);
bool fnx_fstat(fnx_file f, fnx_stat& st);
bool fnx_fstat_file(std::FILE* f, fnx_stat& st);   // through the FILE's descriptor (POSIX fileno, Windows _fileno)
// bytes read into buf at off (as many as are there at the file's end, 0 past it); -1 on error, errno set (on
// Windows EIO — ReadFile's codes are not errno's). Thread-safe: one handle, several readers (pread there, an
// OVERLAPPED ReadFile here)
ssize_t fnx_pread(fnx_file f, void* buf, size_t n, unsigned long long off);

// ---- a read-only mapping of a whole file (mmap PROT_READ MAP_SHARED there; CreateFileMapping + MapViewOfFile
// here). m.size must be the file's size; m.base null when it cannot (errno set); m.handle is the Windows mapping
// object, unused on POSIX
struct fnx_map {
    void* base = nullptr;
    size_t size = 0;
    void* handle = nullptr;
};
bool fnx_map_file(fnx_file f, size_t size, fnx_map& m);
void fnx_unmap(fnx_map& m);

// ---- anonymous memory (MAP_PRIVATE|MAP_ANONYMOUS PROT_READ|WRITE there; VirtualAlloc committed here)
void* fnx_alloc_anon(size_t n);
void fnx_free_anon(void* p, size_t n);

// ---- aligned memory for the Stager's group buffers (posix_memalign there; _aligned_malloc here)
int fnx_memalign(void** p, size_t align, size_t n);
void fnx_aligned_free(void* p);

// ---- the page-cache and I/O-priority hints: no-ops on Windows (see the header comment). fnx_madvise_dontneed
// returns -1 there (nothing was freed, so the loader's "freed" count stays honest), 0 on POSIX as madvise does
void fnx_madvise_willneed(void* p, size_t n);
void fnx_madvise_nohugepage(void* p, size_t n);
int fnx_madvise_dontneed(void* p, size_t n);
void fnx_madvise_random(void* p, size_t n);
void fnx_fadvise_dontneed(fnx_file f, unsigned long long off, unsigned long long len);
// the pages' cache residency, as mincore's vector (one byte per page, & 1): on Windows every page answers "not
// cached" — there is no cheap residency query, and the Stager reads through a plain handle either way
bool fnx_mincore(const void* addr, size_t len, unsigned char* vec);
// this thread at idle I/O priority (POSIX ioprio); nothing on Windows
void fnx_ioprio_idle();
// give the allocator's free lists back (malloc_trim(0) on POSIX; nothing on Windows)
void fnx_heap_trim();
// environment variables: setenv/unsetenv on POSIX, _putenv_s / _putenv("NAME=") (the documented deletion) here
int fnx_setenv(const char* name, const char* value, int overwrite);
void fnx_unsetenv(const char* name);

}  // namespace fnx

#ifndef __builtin_mul_overflow
#define __builtin_mul_overflow(a, b, res) ::fnx::fnx_mul_overflow_u64((uint64_t) (a), (uint64_t) (b), (uint64_t*) (res))
#endif
#ifndef __builtin_add_overflow
#define __builtin_add_overflow(a, b, res) ::fnx::fnx_add_overflow_u64((uint64_t) (a), (uint64_t) (b), (uint64_t*) (res))
#endif

#else  // ---------------------------------------------------------------- POSIX: every fnx_* is the call it stands for

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <malloc.h>
#include <unistd.h>

namespace fnx {

using fnx_file = int;
inline fnx_file fnx_file_bad() { return -1; }
inline bool fnx_file_ok(fnx_file f) { return f >= 0; }

struct fnx_stat {
    unsigned long long size = 0;
};

inline fnx_file fnx_open(const std::string& path) { return ::open(path.c_str(), O_RDONLY); }

inline bool fnx_open_direct(const std::string& path, fnx_file& f) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        if (errno == EINVAL) return false;   // a file system without O_DIRECT (tmpfs): read through the page cache
        f = fnx_file_bad();
        throw std::runtime_error("cannot open " + path + " with O_DIRECT: " + std::strerror(errno));
    }
    f = fd;
    return true;
}

inline void fnx_close(fnx_file f) {
    if (f >= 0) ::close(f);
}

inline bool fnx_fstat(fnx_file f, fnx_stat& st) {
    struct stat s;
    if (::fstat(f, &s) != 0) return false;
    st.size = (unsigned long long) s.st_size;
    return true;
}

inline bool fnx_fstat_file(std::FILE* f, fnx_stat& st) {
    struct stat s;
    if (::fstat(::fileno(f), &s) != 0) return false;
    st.size = (unsigned long long) s.st_size;
    return true;
}

inline ssize_t fnx_pread(fnx_file f, void* buf, size_t n, unsigned long long off) {
    return ::pread(f, buf, n, (off_t) off);
}

struct fnx_map {
    void* base = nullptr;
    size_t size = 0;
    void* handle = nullptr;
};

inline bool fnx_map_file(fnx_file f, size_t size, fnx_map& m) {
    m.size = size;
    m.base = mmap(nullptr, size, PROT_READ, MAP_SHARED, f, 0);
    if (m.base == MAP_FAILED) {
        m.base = nullptr;
        return false;
    }
    return true;
}

inline void fnx_unmap(fnx_map& m) {
    if (m.base) ::munmap(m.base, m.size);
    m.base = nullptr;
}

inline void* fnx_alloc_anon(size_t n) {
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}

inline void fnx_free_anon(void* p, size_t n) {
    if (p) ::munmap(p, n);
}

inline int fnx_memalign(void** p, size_t align, size_t n) { return posix_memalign(p, align, n); }

inline void fnx_aligned_free(void* p) { std::free(p); }

inline void fnx_madvise_willneed(void* p, size_t n) { ::madvise(p, n, MADV_WILLNEED); }
inline void fnx_madvise_nohugepage(void* p, size_t n) { ::madvise(p, n, MADV_NOHUGEPAGE); }
inline int fnx_madvise_dontneed(void* p, size_t n) { return ::madvise(p, n, MADV_DONTNEED); }
inline void fnx_madvise_random(void* p, size_t n) { ::madvise(p, n, MADV_RANDOM); }

inline void fnx_fadvise_dontneed(fnx_file f, unsigned long long off, unsigned long long len) {
    if (f >= 0) ::posix_fadvise(f, (off_t) off, (off_t) len, POSIX_FADV_DONTNEED);
}

inline bool fnx_mincore(const void* addr, size_t len, unsigned char* vec) {
    return ::mincore(const_cast<void*>(addr), len, vec) == 0;
}

inline void fnx_ioprio_idle() {
    ::syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS: this thread */, 0, 3 << 13 /* IOPRIO_CLASS_IDLE */);
}

inline void fnx_heap_trim() { ::malloc_trim(0); }

inline int fnx_setenv(const char* name, const char* value, int overwrite) { return setenv(name, value, overwrite); }

inline void fnx_unsetenv(const char* name) { ::unsetenv(name); }

}  // namespace fnx

#endif
